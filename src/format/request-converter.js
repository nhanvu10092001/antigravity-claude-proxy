/**
 * Request Converter
 * Converts Anthropic Messages API requests to Google Generative AI format
 */

import {
    GEMINI_MAX_OUTPUT_TOKENS,
    getModelFamily,
    isThinkingModel
} from '../constants.js';
import { convertContentToParts, convertRole } from './content-converter.js';
import { sanitizeSchema, cleanSchema } from './schema-sanitizer.js';
import {
    restoreThinkingSignatures,
    removeTrailingThinkingBlocks,
    reorderAssistantContent,
    filterUnsignedThinkingBlocks,
    hasGeminiHistory,
    hasUnsignedThinkingBlocks,
    needsThinkingRecovery,
    closeToolLoopForThinking,
    cleanCacheControl,
    clampGeminiThinkingBudget,
    getGeminiThinkingLevel
} from './thinking-utils.js';
import { logger } from '../utils/logger.js';

// Claude Code injects a billing pseudo-header as a system prompt block, e.g.
// "x-anthropic-billing-header: cc_version=2.1.274.834; cc_entrypoint=sdk-cli;".
// Cloud Code API answers any request containing it with a 429 RESOURCE_EXHAUSTED
// even when quota remains (Issue #375).
const BILLING_HEADER_LINE = /^x-anthropic-billing-header:[^\n]*\n?/gim;

function stripBillingHeader(text) {
    if (typeof text !== 'string' || !/x-anthropic-billing-header:/i.test(text)) return text;
    return text.replace(BILLING_HEADER_LINE, '').trim();
}

/**
 * Convert Anthropic Messages API request to the format expected by Cloud Code
 *
 * Uses Google Generative AI format, but for Claude models:
 * - Keeps tool_result in Anthropic format (required by Claude API)
 *
 * @param {Object} anthropicRequest - Anthropic format request
 * @returns {Object} Request body for Cloud Code API
 */
export function convertAnthropicToGoogle(anthropicRequest) {
    // [CRITICAL FIX] Pre-clean all cache_control fields from messages (Issue #189)
    // Claude Code CLI sends cache_control on various content blocks, but Cloud Code API
    // rejects them with "Extra inputs are not permitted". Clean them proactively here
    // before any other processing, following the pattern from Antigravity-Manager.
    const messages = cleanCacheControl(anthropicRequest.messages || []);

    const { system, max_tokens, temperature, top_p, top_k, stop_sequences, tools, tool_choice, thinking, output_config, reasoning_effort, response_format } = anthropicRequest;
    const modelName = anthropicRequest.model || '';
    const modelFamily = getModelFamily(modelName);
    const isClaudeModel = modelFamily === 'claude';
    const isGeminiModel = modelFamily === 'gemini';
    const isThinking = isThinkingModel(modelName);

    const googleRequest = {
        contents: [],
        generationConfig: {}
    };

    // Handle system instruction
    if (system) {
        let systemParts = [];
        if (typeof system === 'string') {
            systemParts = [{ text: stripBillingHeader(system) }];
        } else if (Array.isArray(system)) {
            // Filter for text blocks as system prompts are usually text
            // Anthropic supports text blocks in system prompts
            systemParts = system
                .filter(block => block.type === 'text')
                .map(block => ({ text: stripBillingHeader(block.text) }));
        }

        // Drop parts left empty once the billing header is stripped
        systemParts = systemParts.filter(part => part.text);

        if (systemParts.length > 0) {
            googleRequest.systemInstruction = {
                parts: systemParts
            };
        }
    }

    // Add interleaved thinking hint for Claude thinking models with tools
    if (isClaudeModel && isThinking && tools && tools.length > 0) {
        const hint = 'Interleaved thinking is enabled. You may think between tool calls and after receiving tool results before deciding the next action or final answer.';
        if (!googleRequest.systemInstruction) {
            googleRequest.systemInstruction = { parts: [{ text: hint }] };
        } else {
            const lastPart = googleRequest.systemInstruction.parts[googleRequest.systemInstruction.parts.length - 1];
            if (lastPart && lastPart.text) {
                lastPart.text = `${lastPart.text}\n\n${hint}`;
            } else {
                googleRequest.systemInstruction.parts.push({ text: hint });
            }
        }
    }

    // Apply thinking recovery for Gemini thinking models when needed
    // Gemini needs recovery for tool loops/interrupted tools (stripped thinking)
    let processedMessages = messages;

    if (isGeminiModel && isThinking && needsThinkingRecovery(messages)) {
        logger.debug('[RequestConverter] Applying thinking recovery for Gemini');
        processedMessages = closeToolLoopForThinking(messages, 'gemini');
    }

    // For Claude: apply recovery for cross-model (Gemini→Claude) or unsigned thinking blocks
    // Unsigned thinking blocks occur when Claude Code strips signatures it doesn't understand
    const needsClaudeRecovery = hasGeminiHistory(messages) || hasUnsignedThinkingBlocks(messages);
    if (isClaudeModel && isThinking && needsClaudeRecovery && needsThinkingRecovery(messages)) {
        logger.debug('[RequestConverter] Applying thinking recovery for Claude');
        processedMessages = closeToolLoopForThinking(messages, 'claude');
    }

    // Convert messages to contents, then filter unsigned thinking blocks
    for (const msg of processedMessages) {
        let msgContent = msg.content;

        // For assistant messages, process thinking blocks and reorder content
        if ((msg.role === 'assistant' || msg.role === 'model') && Array.isArray(msgContent)) {
            // First, try to restore signatures for unsigned thinking blocks from cache
            msgContent = restoreThinkingSignatures(msgContent);
            // Remove trailing unsigned thinking blocks
            msgContent = removeTrailingThinkingBlocks(msgContent);
            // Reorder: thinking first, then text, then tool_use
            msgContent = reorderAssistantContent(msgContent);
        }

        const parts = convertContentToParts(msgContent, isClaudeModel, isGeminiModel);

        // SAFETY: Google API requires at least one part per content message
        // This happens when all thinking blocks are filtered out (unsigned)
        if (parts.length === 0) {
            // Use '.' instead of '' because claude models reject empty text parts.
            // A single period is invisible in practice but satisfies the API requirement.
            logger.warn('[RequestConverter] WARNING: Empty parts array after filtering, adding placeholder');
            parts.push({ text: '.' });
        }

        const content = {
            role: convertRole(msg.role),
            parts: parts
        };
        googleRequest.contents.push(content);
    }

    // Filter unsigned thinking blocks for Claude models
    if (isClaudeModel) {
        googleRequest.contents = filterUnsignedThinkingBlocks(googleRequest.contents);
    }

    // Generation config
    if (max_tokens) {
        googleRequest.generationConfig.maxOutputTokens = max_tokens;
    }
    if (temperature !== undefined) {
        googleRequest.generationConfig.temperature = temperature;
    }
    if (top_p !== undefined) {
        googleRequest.generationConfig.topP = top_p;
    }
    if (top_k !== undefined) {
        googleRequest.generationConfig.topK = top_k;
    }
    if (stop_sequences && stop_sequences.length > 0) {
        googleRequest.generationConfig.stopSequences = stop_sequences;
    }

    // Enable thinking for thinking models (Claude and Gemini 3+), unless explicitly disabled by caller
    const effectiveEffort = (reasoning_effort || output_config?.effort || thinking?.effort || thinking?.level || '').toString().toLowerCase().trim();
    const isThinkingDisabled = thinking === false
        || (typeof thinking === 'string' && ['disabled', 'off', 'none', 'false'].includes(thinking.toLowerCase().trim()))
        || thinking?.type === 'disabled'
        || thinking?.enabled === false
        || thinking?.budget_tokens === 0
        || ['none', 'off', 'disabled'].includes(effectiveEffort);

    const effortBudgetMap = {
        minimal: 2048,
        low: 8192,
        medium: 16000,
        high: 32000,
        max: 64000,
        xhigh: 64000
    };
    const requestedBudgetTokens = thinking?.budget_tokens || effortBudgetMap[effectiveEffort];

    if (isThinking && isThinkingDisabled) {
        if (isGeminiModel) {
            const usesThinkingLevel = getGeminiThinkingLevel(modelName) !== null;
            googleRequest.generationConfig.thinkingConfig = usesThinkingLevel
                ? {
                    includeThoughts: false,
                    thinkingLevel: 'LOW'
                }
                : {
                    includeThoughts: false,
                    thinkingBudget: 0
                };
            logger.debug(
                usesThinkingLevel
                    ? '[RequestConverter] Gemini thinking explicitly disabled (thinkingLevel: LOW, includeThoughts: false)'
                    : '[RequestConverter] Gemini thinking explicitly disabled (thinkingBudget: 0, includeThoughts: false)'
            );
        } else {
            logger.debug('[RequestConverter] Claude thinking explicitly disabled');
        }
    } else if (isThinking) {
        if (isClaudeModel) {
            // Claude thinking config
            const thinkingConfig = {
                include_thoughts: true
            };

            // Cloud Code API requires thinking_budget to actually produce thinking blocks.
            // Without it, include_thoughts alone is ignored and Claude falls back to
            // <thinking> XML tags in text. Default to 32000 when not provided (e.g. adaptive mode).
            const thinkingBudget = requestedBudgetTokens || 32000;
            thinkingConfig.thinking_budget = thinkingBudget;
            logger.debug(`[RequestConverter] Claude thinking enabled with budget: ${thinkingBudget}${!requestedBudgetTokens ? ' (default)' : ''}`);

            // Validate max_tokens > thinking_budget as required by the API
            const currentMaxTokens = googleRequest.generationConfig.maxOutputTokens;
            if (currentMaxTokens && currentMaxTokens <= thinkingBudget) {
                const adjustedMaxTokens = thinkingBudget + 8192;
                if (requestedBudgetTokens) {
                    logger.warn(`[RequestConverter] max_tokens (${currentMaxTokens}) <= thinking_budget (${thinkingBudget}). Adjusting to ${adjustedMaxTokens} to satisfy API requirements`);
                } else {
                    logger.debug(`[RequestConverter] Adjusting max_tokens to ${adjustedMaxTokens} for default thinking budget`);
                }
                googleRequest.generationConfig.maxOutputTokens = adjustedMaxTokens;
            }

            googleRequest.generationConfig.thinkingConfig = thinkingConfig;
        } else if (isGeminiModel) {
            // Gemini thinking config (uses camelCase)
            // Models like Gemini 4 Argon use thinkingLevel ("LOW" | "MEDIUM" | "HIGH") with
            // thinkingBudget: -1 (mutually exclusive with thinkingBudget in Antigravity 2.x).
            const thinkingLevel = getGeminiThinkingLevel(modelName, { thinking, effort: effectiveEffort });
            const thinkingConfig = thinkingLevel
                ? {
                    includeThoughts: true,
                    thinkingLevel
                }
                : {
                    includeThoughts: true,
                    thinkingBudget: clampGeminiThinkingBudget(modelName, requestedBudgetTokens)
                };
            logger.debug(
                thinkingLevel
                    ? `[RequestConverter] Gemini thinking enabled with level: ${thinkingLevel}`
                    : `[RequestConverter] Gemini thinking enabled with budget: ${thinkingConfig.thinkingBudget}`
            );

            googleRequest.generationConfig.thinkingConfig = thinkingConfig;
        }
    }

    // Convert tools to Google format
    if (tools && tools.length > 0) {
        const functionDeclarations = tools.map((tool, idx) => {
            // Extract name from various possible locations
            const name = tool.name || tool.function?.name || tool.custom?.name || `tool-${idx}`;

            // Extract description from various possible locations
            const description = tool.description || tool.function?.description || tool.custom?.description || '';

            // Extract schema from various possible locations
            const schema = tool.input_schema
                || tool.function?.input_schema
                || tool.function?.parameters
                || tool.custom?.input_schema
                || tool.parameters
                || { type: 'object' };

            // Sanitize schema for general compatibility
            let parameters = sanitizeSchema(schema);

            // Apply Google-format cleaning for ALL models since they all go through
            // Cloud Code API which validates schemas using Google's protobuf format.
            // This fixes issue #82: /compact command fails with schema transformation error
            // "Proto field is not repeating, cannot start list" for Claude models.
            parameters = cleanSchema(parameters);

            return {
                name: String(name).replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64),
                description: description,
                parameters
            };
        });

        googleRequest.tools = [{ functionDeclarations }];
        logger.debug(`[RequestConverter] Tools: ${JSON.stringify(googleRequest.tools).substring(0, 300)}`);

        // Configure functionCallingConfig based on tool_choice (or default to VALIDATED for Claude)
        const choiceType = typeof tool_choice === 'string' ? tool_choice : tool_choice?.type;
        const targetToolName = tool_choice?.name || tool_choice?.function?.name;

        if (choiceType === 'none') {
            googleRequest.toolConfig = {
                functionCallingConfig: {
                    mode: 'NONE'
                }
            };
        } else if ((choiceType === 'tool' || choiceType === 'function') && targetToolName) {
            const sanitizedTarget = String(targetToolName).replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64);
            googleRequest.toolConfig = {
                functionCallingConfig: {
                    mode: 'ANY',
                    allowedFunctionNames: [sanitizedTarget]
                }
            };
        } else if (choiceType === 'any' || choiceType === 'required') {
            googleRequest.toolConfig = {
                functionCallingConfig: {
                    mode: 'ANY'
                }
            };
        } else if (isClaudeModel) {
            // For Claude models, set functionCallingConfig.mode = "VALIDATED"
            // This ensures strict parameter validation (matches opencode-antigravity-auth)
            googleRequest.toolConfig = {
                functionCallingConfig: {
                    mode: 'VALIDATED'
                }
            };
        }
    }

    // Handle response_format (JSON object mode and Structured Outputs json_schema)
    if (response_format && typeof response_format === 'object') {
        const appendSystemHint = (hintText) => {
            if (!googleRequest.systemInstruction) {
                googleRequest.systemInstruction = { parts: [{ text: hintText }] };
            } else {
                const lastPart = googleRequest.systemInstruction.parts[googleRequest.systemInstruction.parts.length - 1];
                if (lastPart && lastPart.text) {
                    lastPart.text = `${lastPart.text}\n\n${hintText}`;
                } else {
                    googleRequest.systemInstruction.parts.push({ text: hintText });
                }
            }
        };

        if (response_format.type === 'json_object') {
            if (isGeminiModel && (!tools || tools.length === 0)) {
                googleRequest.generationConfig.responseMimeType = 'application/json';
            }
            appendSystemHint('IMPORTANT: Respond with a valid JSON object only. Do not wrap the JSON in markdown code fences or add explanatory text.');
        } else if (response_format.type === 'json_schema') {
            const schemaSpec = response_format.json_schema || {};
            const rawSchema = schemaSpec.schema || response_format.schema;
            if (isGeminiModel && (!tools || tools.length === 0) && rawSchema) {
                googleRequest.generationConfig.responseMimeType = 'application/json';
                googleRequest.generationConfig.responseSchema = cleanSchema(sanitizeSchema(rawSchema));
            }
            if (rawSchema) {
                const schemaName = schemaSpec.name ? ` (${schemaSpec.name})` : '';
                appendSystemHint(
                    `IMPORTANT: Respond with a valid JSON object${schemaName} that strictly conforms to the following JSON Schema. Do not wrap the JSON in markdown code fences or include any text outside the JSON:\n${JSON.stringify(rawSchema)}`
                );
            } else {
                appendSystemHint('IMPORTANT: Respond with a valid JSON object only.');
            }
        }
    }

    // Cap max tokens for Gemini models
    if (isGeminiModel && googleRequest.generationConfig.maxOutputTokens > GEMINI_MAX_OUTPUT_TOKENS) {
        logger.debug(`[RequestConverter] Capping Gemini max_tokens from ${googleRequest.generationConfig.maxOutputTokens} to ${GEMINI_MAX_OUTPUT_TOKENS}`);
        googleRequest.generationConfig.maxOutputTokens = GEMINI_MAX_OUTPUT_TOKENS;
    }

    return googleRequest;
}
