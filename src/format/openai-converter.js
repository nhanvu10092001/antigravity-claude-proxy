/**
 * OpenAI Format Converter
 * Converts between OpenAI Chat Completions / Legacy Completions API formats
 * and the internal Anthropic Messages format used by CloudCode handlers.
 */

import crypto from 'crypto';
import {
    getCachedSignature,
    getCachedSignatureByThinkingText,
    getCachedTurnThinkingByToolId
} from './signature-cache.js';
import { logger } from '../utils/logger.js';

const THINK_TAG_REGEX = /^<think>\s*([\s\S]*?)\s*<\/think>\s*/i;

/**
 * Resolve the desired thinking output format for OpenAI responses.
 * Priority: request body `thinking_format` > query `?thinking_format` > header `x-thinking-format` > config.openaiThinkingFormat > 'reasoning_content'
 *
 * @param {Object} req - Express request object (or options object)
 * @param {Object} [appConfig] - Application config object
 * @returns {'reasoning_content' | 'think_tags' | 'both' | 'none'}
 */
export function resolveThinkingFormat(req, appConfig = {}) {
    const raw = (
        req?.body?.thinking_format ||
        req?.query?.thinking_format ||
        req?.headers?.['x-thinking-format'] ||
        appConfig?.openaiThinkingFormat ||
        'reasoning_content'
    ).toString().toLowerCase().trim();

    if (raw === 'think_tags' || raw === 'think' || raw === 'tags' || raw === 'xml') {
        return 'think_tags';
    }
    if (raw === 'both') {
        return 'both';
    }
    if (raw === 'none' || raw === 'hidden' || raw === 'false') {
        return 'none';
    }
    return 'reasoning_content';
}

/**
 * Safely parse JSON string tool arguments into an object.
 *
 * @param {string|Object} rawArgs - Raw arguments from OpenAI tool_call
 * @returns {Object} Parsed arguments object
 */
export function safeParseJsonArgs(rawArgs) {
    if (!rawArgs) return {};
    if (typeof rawArgs === 'object' && !Array.isArray(rawArgs)) return rawArgs;
    if (typeof rawArgs !== 'string') return { value: rawArgs };

    const trimmed = rawArgs.trim();
    if (!trimmed) return {};

    try {
        const parsed = JSON.parse(trimmed);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
            return parsed;
        }
        return { value: parsed };
    } catch {
        logger.debug(`[OpenAIConverter] Failed to parse tool arguments as JSON, wrapping raw string`);
        return { _raw: rawArgs };
    }
}

/**
 * Parse a data URI (e.g. "data:image/png;base64,iVBOR...") into mimeType and base64 data.
 *
 * @param {string} url - Data URI or HTTP URL
 * @param {string} [defaultMimeType='image/jpeg'] - Fallback MIME type
 * @returns {{ type: 'base64'|'url', media_type: string, data?: string, url?: string }}
 */
export function parseDataUriOrUrl(url, defaultMimeType = 'image/jpeg') {
    if (typeof url !== 'string') {
        return { type: 'url', media_type: defaultMimeType, url: String(url || '') };
    }

    const dataUriMatch = url.match(/^data:([^;,]+)?(?:;charset=[^;,]+)?;base64,([\s\S]+)$/i);
    if (dataUriMatch) {
        return {
            type: 'base64',
            media_type: (dataUriMatch[1] || defaultMimeType).trim(),
            data: dataUriMatch[2].replace(/\s+/g, '')
        };
    }

    return {
        type: 'url',
        media_type: defaultMimeType,
        url
    };
}

/**
 * Map OpenAI reasoning_effort / reasoning / thinking parameters to Anthropic thinking config.
 *
 * @param {Object} openaiRequest - OpenAI format request body
 * @returns {Object|undefined} Anthropic-compatible thinking config
 */
export function resolveThinkingFromOpenAI(openaiRequest) {
    if (!openaiRequest || typeof openaiRequest !== 'object') return undefined;

    const { thinking, reasoning, reasoning_effort, thinking_budget, extra_body } = openaiRequest;
    const effectiveThinking = thinking ?? extra_body?.thinking;
    const effectiveReasoning = reasoning ?? extra_body?.reasoning;
    const effectiveEffort = reasoning_effort ?? effectiveReasoning?.effort ?? extra_body?.reasoning_effort;
    const effectiveBudget = thinking_budget ?? effectiveReasoning?.budget_tokens ?? effectiveReasoning?.max_tokens ?? extra_body?.thinking_budget;

    // 1. Explicit Anthropic-style thinking object or boolean
    if (effectiveThinking !== undefined) {
        if (effectiveThinking === false || effectiveThinking?.type === 'disabled' || effectiveThinking?.budget_tokens === 0) {
            return { type: 'disabled', budget_tokens: 0 };
        }
        if (effectiveThinking === true) {
            return { type: 'enabled', budget_tokens: Number(effectiveBudget) || 32000 };
        }
        if (typeof effectiveThinking === 'object') {
            return effectiveThinking;
        }
    }

    // 2. Explicit reasoning object disable
    if (effectiveReasoning && (effectiveReasoning.enabled === false || effectiveReasoning.exclude === true)) {
        return { type: 'disabled', budget_tokens: 0 };
    }

    // 3. Explicit numeric thinking budget
    if (effectiveBudget !== undefined && effectiveBudget !== null) {
        const numBudget = Number(effectiveBudget);
        if (!Number.isNaN(numBudget)) {
            if (numBudget <= 0) {
                return { type: 'disabled', budget_tokens: 0 };
            }
            return { type: 'enabled', budget_tokens: numBudget };
        }
    }

    // 4. OpenAI reasoning_effort string ("none", "minimal", "low", "medium", "high", "max")
    if (typeof effectiveEffort === 'string') {
        const effort = effectiveEffort.toLowerCase().trim();
        const effortBudgetMap = {
            'none': 0,
            'off': 0,
            'disabled': 0,
            'minimal': 2048,
            'low': 8192,
            'medium': 16000,
            'high': 32000,
            'max': 64000,
            'xhigh': 64000
        };

        if (effort in effortBudgetMap) {
            const budget = effortBudgetMap[effort];
            if (budget === 0) {
                return { type: 'disabled', budget_tokens: 0 };
            }
            return { type: 'enabled', budget_tokens: budget };
        }
    }

    return undefined;
}

/**
 * Convert OpenAI content (string or array of parts) into Anthropic content blocks.
 *
 * @param {string|Array|Object} content - OpenAI message content
 * @returns {Array<Object>} Array of Anthropic content blocks
 */
export function convertOpenAIContentToAnthropicBlocks(content) {
    if (content === null || content === undefined) {
        return [];
    }

    if (typeof content === 'string') {
        return content ? [{ type: 'text', text: content }] : [];
    }

    if (!Array.isArray(content)) {
        if (typeof content === 'object') {
            return convertOpenAIContentToAnthropicBlocks([content]);
        }
        return [{ type: 'text', text: String(content) }];
    }

    const blocks = [];

    for (const part of content) {
        if (!part) continue;

        if (typeof part === 'string') {
            if (part) blocks.push({ type: 'text', text: part });
            continue;
        }

        const partType = part.type;

        if (partType === 'text' || partType === 'input_text' || partType === 'output_text' || partType === 'refusal') {
            const textVal = part.text ?? part.refusal ?? part.content ?? '';
            if (textVal !== '') {
                blocks.push({ type: 'text', text: String(textVal) });
            }
        } else if (partType === 'image_url' || partType === 'input_image') {
            const rawUrl = typeof part.image_url === 'string'
                ? part.image_url
                : (part.image_url?.url || part.url || part.image_data || '');
            if (rawUrl) {
                const source = parseDataUriOrUrl(rawUrl, 'image/jpeg');
                blocks.push({
                    type: 'image',
                    source
                });
            }
        } else if (partType === 'input_audio') {
            const audioData = part.input_audio?.data || part.data;
            const format = (part.input_audio?.format || part.format || 'wav').toLowerCase();
            const mimeMap = {
                'wav': 'audio/wav',
                'mp3': 'audio/mp3',
                'mpeg': 'audio/mpeg',
                'ogg': 'audio/ogg',
                'flac': 'audio/flac',
                'aac': 'audio/aac',
                'webm': 'audio/webm'
            };
            if (audioData) {
                blocks.push({
                    type: 'audio',
                    source: {
                        type: 'base64',
                        media_type: mimeMap[format] || `audio/${format}`,
                        data: audioData.replace(/\s+/g, '')
                    }
                });
            }
        } else if (partType === 'file' || partType === 'input_file') {
            const fileObj = part.file || part;
            const fileData = fileObj.file_data || fileObj.data;
            const fileUrl = fileObj.file_url || fileObj.url;
            const filename = (fileObj.filename || '').toLowerCase();
            const defaultMime = filename.endsWith('.txt')
                ? 'text/plain'
                : filename.endsWith('.csv')
                    ? 'text/csv'
                    : 'application/pdf';

            if (fileData) {
                const parsed = parseDataUriOrUrl(
                    fileData.startsWith('data:') ? fileData : `data:${defaultMime};base64,${fileData}`,
                    defaultMime
                );
                blocks.push({
                    type: 'document',
                    source: parsed
                });
            } else if (fileUrl) {
                blocks.push({
                    type: 'document',
                    source: {
                        type: 'url',
                        media_type: defaultMime,
                        url: fileUrl
                    }
                });
            }
        } else if (partType === 'image' || partType === 'document' || partType === 'audio' || partType === 'tool_use' || partType === 'tool_result' || partType === 'thinking') {
            // Pass through native Anthropic content blocks if already in Anthropic format
            blocks.push(part);
        }
    }

    return blocks;
}

/**
 * Convert OpenAI tool_choice / function_call to Anthropic tool_choice format.
 *
 * @param {string|Object} toolChoice - OpenAI tool_choice or function_call
 * @returns {Object|undefined} Normalized Anthropic tool_choice
 */
export function convertOpenAIToolChoice(toolChoice) {
    if (toolChoice === undefined || toolChoice === null) return undefined;

    if (typeof toolChoice === 'string') {
        const lower = toolChoice.toLowerCase().trim();
        if (lower === 'none') return { type: 'none' };
        if (lower === 'auto') return { type: 'auto' };
        if (lower === 'required' || lower === 'any') return { type: 'any' };
        return undefined;
    }

    if (typeof toolChoice === 'object') {
        if (toolChoice.type === 'none') return { type: 'none' };
        if (toolChoice.type === 'auto') return { type: 'auto' };
        if (toolChoice.type === 'any' || toolChoice.type === 'required') return { type: 'any' };

        const fnName = toolChoice.function?.name || toolChoice.name;
        if (fnName) {
            return {
                type: 'tool',
                name: fnName
            };
        }
    }

    return undefined;
}

/**
 * Convert an OpenAI Chat Completions request body into an internal Anthropic Messages request.
 *
 * @param {Object} openaiRequest - OpenAI `/v1/chat/completions` request body
 * @returns {Object} Normalized Anthropic request object
 */
export function convertOpenAIChatToAnthropic(openaiRequest) {
    const {
        model,
        messages = [],
        tools,
        functions,
        tool_choice,
        function_call,
        parallel_tool_calls,
        max_tokens,
        max_completion_tokens,
        temperature,
        top_p,
        top_k,
        stop,
        stream,
        response_format
    } = openaiRequest;

    const systemParts = [];
    const anthropicMessages = [];
    const toolCallIdToName = new Map();

    for (const msg of messages) {
        if (!msg || typeof msg !== 'object') continue;
        const role = (msg.role || 'user').toLowerCase();

        // 1. System / Developer messages -> accumulate into top-level `system`
        if (role === 'system' || role === 'developer') {
            const blocks = convertOpenAIContentToAnthropicBlocks(msg.content);
            for (const b of blocks) {
                if (b.type === 'text' && b.text) {
                    systemParts.push(b.text);
                }
            }
            continue;
        }

        // 2. Tool / Function result messages -> convert to tool_result inside a 'user' message
        // Consecutive tool messages MUST be merged into a single 'user' message for parallel tool calls.
        if (role === 'tool' || role === 'function') {
            const toolUseId = msg.tool_call_id || msg.id || msg.name || `call_${crypto.randomBytes(8).toString('hex')}`;
            const resolvedName = msg.name || toolCallIdToName.get(toolUseId) || toolUseId;

            let resultContent = '';
            if (typeof msg.content === 'string') {
                resultContent = msg.content;
            } else if (Array.isArray(msg.content)) {
                const convertedParts = convertOpenAIContentToAnthropicBlocks(msg.content);
                resultContent = convertedParts.length > 0 ? convertedParts : '';
            } else if (msg.content !== null && msg.content !== undefined) {
                resultContent = JSON.stringify(msg.content);
            }

            const toolResultBlock = {
                type: 'tool_result',
                tool_use_id: toolUseId,
                name: resolvedName,
                content: resultContent
            };

            if (msg.is_error === true) {
                toolResultBlock.is_error = true;
            }

            const prevMsg = anthropicMessages[anthropicMessages.length - 1];
            if (
                prevMsg &&
                prevMsg.role === 'user' &&
                Array.isArray(prevMsg.content) &&
                prevMsg.content.every(b => b.type === 'tool_result')
            ) {
                prevMsg.content.push(toolResultBlock);
            } else {
                anthropicMessages.push({
                    role: 'user',
                    content: [toolResultBlock]
                });
            }
            continue;
        }

        // 3. Assistant messages -> handle thinking/reasoning, text, and tool_calls
        if (role === 'assistant' || role === 'model') {
            const assistantBlocks = [];
            let rawTextContent = msg.content;
            let extractedThinkTagText = null;

            // Extract <think>...</think> if present at the start of string content
            if (typeof rawTextContent === 'string') {
                const thinkMatch = rawTextContent.match(THINK_TAG_REGEX);
                if (thinkMatch) {
                    extractedThinkTagText = thinkMatch[1];
                    rawTextContent = rawTextContent.slice(thinkMatch[0].length);
                }
            }

            // Collect explicit reasoning_content / reasoning / thinking blocks
            const explicitReasoning =
                (typeof msg.reasoning_content === 'string' && msg.reasoning_content) ||
                (typeof msg.reasoning === 'string' && msg.reasoning) ||
                (typeof msg.thinking === 'string' && msg.thinking) ||
                extractedThinkTagText ||
                null;

            const rawToolCalls = Array.isArray(msg.tool_calls)
                ? msg.tool_calls
                : (msg.function_call ? [{ id: `call_${crypto.randomBytes(8).toString('hex')}`, type: 'function', function: msg.function_call }] : []);

            const firstToolId = rawToolCalls[0]?.id;

            if (Array.isArray(msg.thinking_blocks) && msg.thinking_blocks.length > 0) {
                for (const tb of msg.thinking_blocks) {
                    if (tb && (tb.thinking || tb.text)) {
                        const text = tb.thinking || tb.text;
                        const sig = tb.signature || getCachedSignatureByThinkingText(text)?.signature || '';
                        assistantBlocks.push({
                            type: 'thinking',
                            thinking: text,
                            ...(sig ? { signature: sig } : {})
                        });
                    }
                }
            } else if (explicitReasoning) {
                let signature = msg.signature || msg.thinking_signature || '';
                if (!signature) {
                    const cachedByText = getCachedSignatureByThinkingText(explicitReasoning);
                    if (cachedByText?.signature) {
                        signature = cachedByText.signature;
                    } else if (firstToolId) {
                        const cachedTurnBlocks = getCachedTurnThinkingByToolId(firstToolId);
                        if (cachedTurnBlocks && cachedTurnBlocks.length > 0) {
                            signature = cachedTurnBlocks[0].signature;
                        }
                    }
                }

                assistantBlocks.push({
                    type: 'thinking',
                    thinking: explicitReasoning,
                    ...(signature ? { signature } : {})
                });
            } else if (firstToolId) {
                // Client stripped reasoning_content on a tool-call turn: restore signed thinking blocks from cache
                const cachedTurnBlocks = getCachedTurnThinkingByToolId(firstToolId);
                if (cachedTurnBlocks && cachedTurnBlocks.length > 0) {
                    for (const b of cachedTurnBlocks) {
                        assistantBlocks.push({
                            type: 'thinking',
                            thinking: b.thinking,
                            signature: b.signature
                        });
                    }
                }
            }

            // Convert main assistant content (text / multimodal)
            const contentBlocks = convertOpenAIContentToAnthropicBlocks(rawTextContent);
            for (const block of contentBlocks) {
                if (block.type === 'text' && typeof block.text === 'string') {
                    const match = block.text.match(THINK_TAG_REGEX);
                    if (match && assistantBlocks.every(b => b.type !== 'thinking')) {
                        const thinkText = match[1];
                        const sig = getCachedSignatureByThinkingText(thinkText)?.signature || '';
                        assistantBlocks.unshift({
                            type: 'thinking',
                            thinking: thinkText,
                            ...(sig ? { signature: sig } : {})
                        });
                        const remaining = block.text.slice(match[0].length);
                        if (remaining) {
                            assistantBlocks.push({ type: 'text', text: remaining });
                        }
                        continue;
                    }
                }
                assistantBlocks.push(block);
            }

            // Convert tool_calls to tool_use blocks
            for (let i = 0; i < rawToolCalls.length; i++) {
                const tc = rawToolCalls[i];
                if (!tc) continue;
                const fn = tc.function || tc;
                const toolId = tc.id || `toolu_${crypto.randomBytes(12).toString('hex')}`;
                const toolName = fn.name || `tool_${i}`;
                const toolInput = safeParseJsonArgs(fn.arguments ?? fn.input);

                toolCallIdToName.set(toolId, toolName);

                const toolUseBlock = {
                    type: 'tool_use',
                    id: toolId,
                    name: toolName,
                    input: toolInput
                };

                const thoughtSig = tc.thoughtSignature || getCachedSignature(toolId);
                if (thoughtSig) {
                    toolUseBlock.thoughtSignature = thoughtSig;
                }

                assistantBlocks.push(toolUseBlock);
            }

            if (assistantBlocks.length === 0) {
                assistantBlocks.push({ type: 'text', text: '' });
            }

            const prevMsg = anthropicMessages[anthropicMessages.length - 1];
            if (prevMsg && prevMsg.role === 'assistant') {
                prevMsg.content = [
                    ...(Array.isArray(prevMsg.content) ? prevMsg.content : [{ type: 'text', text: String(prevMsg.content) }]),
                    ...assistantBlocks
                ];
            } else {
                anthropicMessages.push({
                    role: 'assistant',
                    content: assistantBlocks
                });
            }
            continue;
        }

        // 4. User messages (default)
        const userBlocks = convertOpenAIContentToAnthropicBlocks(msg.content);
        const normalizedUserBlocks = userBlocks.length > 0 ? userBlocks : [{ type: 'text', text: '' }];

        const prevMsg = anthropicMessages[anthropicMessages.length - 1];
        if (
            prevMsg &&
            prevMsg.role === 'user' &&
            Array.isArray(prevMsg.content) &&
            !prevMsg.content.some(b => b.type === 'tool_result')
        ) {
            prevMsg.content.push(...normalizedUserBlocks);
        } else {
            anthropicMessages.push({
                role: 'user',
                content: normalizedUserBlocks
            });
        }
    }

    // Normalize tools (support both `tools` and legacy `functions`)
    let normalizedTools;
    const rawTools = Array.isArray(tools) && tools.length > 0
        ? tools
        : (Array.isArray(functions) && functions.length > 0
            ? functions.map(fn => ({ type: 'function', function: fn }))
            : null);

    if (rawTools) {
        normalizedTools = rawTools.map((t, idx) => {
            const fn = t.function || t.custom || t;
            return {
                name: fn.name || t.name || `tool_${idx}`,
                description: fn.description || t.description || '',
                input_schema: fn.parameters || fn.input_schema || t.input_schema || t.parameters || { type: 'object', properties: {} }
            };
        });
    }

    // Handle parallel_tool_calls: false hint
    if (parallel_tool_calls === false && normalizedTools && normalizedTools.length > 0) {
        systemParts.push('IMPORTANT: Do not make parallel tool calls. Invoke at most one tool per turn.');
    }

    // Normalize stop sequences
    let stopSequences;
    if (typeof stop === 'string' && stop.length > 0) {
        stopSequences = [stop];
    } else if (Array.isArray(stop) && stop.length > 0) {
        stopSequences = stop.filter(s => typeof s === 'string' && s.length > 0);
    }

    const effectiveMaxTokens = max_completion_tokens ?? max_tokens ?? 4096;
    const normalizedToolChoice = convertOpenAIToolChoice(tool_choice ?? function_call);
    const resolvedThinking = resolveThinkingFromOpenAI(openaiRequest);

    const anthropicRequest = {
        model: model || 'claude-sonnet-4-6',
        messages: anthropicMessages,
        max_tokens: effectiveMaxTokens,
        stream: Boolean(stream)
    };

    if (systemParts.length > 0) {
        anthropicRequest.system = systemParts.join('\n\n');
    }
    if (normalizedTools && normalizedTools.length > 0) {
        anthropicRequest.tools = normalizedTools;
    }
    if (normalizedToolChoice) {
        anthropicRequest.tool_choice = normalizedToolChoice;
    }
    if (resolvedThinking !== undefined) {
        anthropicRequest.thinking = resolvedThinking;
    }
    if (temperature !== undefined && temperature !== null) {
        anthropicRequest.temperature = temperature;
    }
    if (top_p !== undefined && top_p !== null) {
        anthropicRequest.top_p = top_p;
    }
    if (top_k !== undefined && top_k !== null) {
        anthropicRequest.top_k = top_k;
    }
    if (stopSequences && stopSequences.length > 0) {
        anthropicRequest.stop_sequences = stopSequences;
    }
    if (response_format && typeof response_format === 'object') {
        anthropicRequest.response_format = response_format;
    }

    return anthropicRequest;
}

/**
 * Map Anthropic stop_reason to OpenAI finish_reason.
 *
 * @param {string} stopReason - Anthropic stop_reason
 * @param {boolean} [isLegacyFunctionCall=false] - Whether request used legacy `functions`
 * @returns {'stop' | 'length' | 'tool_calls' | 'function_call'}
 */
export function mapStopReasonToOpenAI(stopReason, isLegacyFunctionCall = false) {
    if (stopReason === 'max_tokens') return 'length';
    if (stopReason === 'tool_use') return isLegacyFunctionCall ? 'function_call' : 'tool_calls';
    if (stopReason === 'end_turn' || stopReason === 'stop_sequence') return 'stop';
    return 'stop';
}

/**
 * Build OpenAI usage object from Anthropic usage metadata.
 *
 * @param {Object} anthropicUsage - Anthropic usage object
 * @param {string} [reasoningText=''] - Accumulated thinking text to estimate reasoning_tokens
 * @returns {Object} OpenAI usage object
 */
export function buildOpenAIUsage(anthropicUsage = {}, reasoningText = '') {
    const inputTokens = anthropicUsage.input_tokens || 0;
    const cachedTokens = anthropicUsage.cache_read_input_tokens || 0;
    const promptTokens = inputTokens + cachedTokens;
    const completionTokens = anthropicUsage.output_tokens || 0;
    const estimatedReasoningTokens = reasoningText
        ? Math.min(completionTokens || Math.ceil(reasoningText.length / 4), Math.ceil(reasoningText.length / 4))
        : 0;

    return {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: promptTokens + completionTokens,
        prompt_tokens_details: {
            cached_tokens: cachedTokens,
            audio_tokens: 0
        },
        completion_tokens_details: {
            reasoning_tokens: estimatedReasoningTokens,
            audio_tokens: 0,
            accepted_prediction_tokens: 0,
            rejected_prediction_tokens: 0
        }
    };
}

/**
 * Convert an Anthropic Messages API response to an OpenAI Chat Completion response.
 *
 * @param {Object} anthropicResponse - Anthropic format response from sendMessage()
 * @param {string} requestedModel - Model name requested by the client
 * @param {Object} [options={}] - Formatting options
 * @param {'reasoning_content'|'think_tags'|'both'|'none'} [options.thinkingFormat='reasoning_content']
 * @param {boolean} [options.isLegacyFunctions=false]
 * @returns {Object} OpenAI `chat.completion` object
 */
export function convertAnthropicToOpenAIChat(anthropicResponse, requestedModel, options = {}) {
    const thinkingFormat = options.thinkingFormat || 'reasoning_content';
    const isLegacyFunctions = Boolean(options.isLegacyFunctions);
    const contentBlocks = Array.isArray(anthropicResponse.content) ? anthropicResponse.content : [];

    const thinkingParts = [];
    const textParts = [];
    const toolCalls = [];

    for (const block of contentBlocks) {
        if (!block) continue;
        if (block.type === 'thinking' && block.thinking) {
            thinkingParts.push(block.thinking);
        } else if (block.type === 'text' && block.text !== undefined) {
            textParts.push(block.text);
        } else if (block.type === 'image' && block.source?.data) {
            const mime = block.source.media_type || 'image/png';
            textParts.push(`![image](data:${mime};base64,${block.source.data})`);
        } else if (block.type === 'tool_use') {
            const callId = block.id || `call_${crypto.randomBytes(12).toString('hex')}`;
            const argsString = typeof block.input === 'string'
                ? block.input
                : JSON.stringify(block.input || {});
            const toolCall = {
                id: callId,
                type: 'function',
                function: {
                    name: block.name,
                    arguments: argsString
                }
            };
            if (block.thoughtSignature) {
                toolCall.thoughtSignature = block.thoughtSignature;
            }
            toolCalls.push(toolCall);
        }
    }

    const reasoningText = thinkingParts.join('\n\n');
    let finalContent = textParts.join('');

    if (reasoningText && (thinkingFormat === 'think_tags' || thinkingFormat === 'both')) {
        finalContent = `<think>\n${reasoningText}\n</think>\n\n${finalContent}`;
    }

    const message = {
        role: 'assistant',
        content: (finalContent === '' && toolCalls.length > 0) ? null : finalContent
    };

    if (reasoningText && (thinkingFormat === 'reasoning_content' || thinkingFormat === 'both')) {
        message.reasoning_content = reasoningText;
        message.reasoning = reasoningText;
    }

    if (toolCalls.length > 0) {
        if (isLegacyFunctions) {
            message.function_call = toolCalls[0].function;
        } else {
            message.tool_calls = toolCalls;
        }
    }

    const rawId = anthropicResponse.id
        ? anthropicResponse.id.replace(/^msg_/, '')
        : crypto.randomBytes(12).toString('hex');

    return {
        id: `chatcmpl-${rawId}`,
        object: 'chat.completion',
        created: Math.floor(Date.now() / 1000),
        model: requestedModel || anthropicResponse.model,
        system_fingerprint: `fp_antigravity`,
        choices: [
            {
                index: 0,
                message,
                logprobs: null,
                finish_reason: mapStopReasonToOpenAI(
                    anthropicResponse.stop_reason || (toolCalls.length > 0 ? 'tool_use' : 'end_turn'),
                    isLegacyFunctions
                )
            }
        ],
        usage: buildOpenAIUsage(anthropicResponse.usage, reasoningText)
    };
}

/**
 * Transform an async generator of Anthropic SSE events into OpenAI Chat Completion SSE chunks.
 *
 * @param {AsyncGenerator<Object>} anthropicStream - Generator from sendMessageStream()
 * @param {string} requestedModel - Model name requested by the client
 * @param {Object} [options={}] - Streaming options
 * @param {'reasoning_content'|'think_tags'|'both'|'none'} [options.thinkingFormat='reasoning_content']
 * @param {boolean} [options.includeUsage=false] - Whether to emit final usage chunk
 * @param {boolean} [options.isLegacyFunctions=false]
 * @yields {Object} OpenAI `chat.completion.chunk` objects
 */
export async function* streamOpenAIChatCompletion(anthropicStream, requestedModel, options = {}) {
    const thinkingFormat = options.thinkingFormat || 'reasoning_content';
    const includeUsage = Boolean(options.includeUsage);
    const isLegacyFunctions = Boolean(options.isLegacyFunctions);

    let completionId = `chatcmpl-${crypto.randomBytes(12).toString('hex')}`;
    const created = Math.floor(Date.now() / 1000);
    let hasSentRoleChunk = false;
    let toolCallIndex = -1;
    let inThinkTagBlock = false;
    let accumulatedReasoningText = '';
    let inputTokens = 0;
    let outputTokens = 0;
    let cacheReadTokens = 0;
    let finishReason = 'stop';

    const makeChunk = (delta, finish_reason = null, usage = undefined) => {
        const chunk = {
            id: completionId,
            object: 'chat.completion.chunk',
            created,
            model: requestedModel,
            system_fingerprint: 'fp_antigravity',
            choices: [
                {
                    index: 0,
                    delta,
                    logprobs: null,
                    finish_reason
                }
            ]
        };
        if (usage !== undefined) {
            chunk.usage = usage;
        }
        return chunk;
    };

    for await (const event of anthropicStream) {
        if (!event || typeof event !== 'object') continue;

        if (event.type === 'message_start') {
            if (event.message?.id) {
                completionId = `chatcmpl-${event.message.id.replace(/^msg_/, '')}`;
            }
            if (event.message?.usage) {
                inputTokens = event.message.usage.input_tokens || 0;
                cacheReadTokens = event.message.usage.cache_read_input_tokens || 0;
            }
            if (!hasSentRoleChunk) {
                hasSentRoleChunk = true;
                yield makeChunk({ role: 'assistant', content: '' });
            }
            continue;
        }

        if (!hasSentRoleChunk) {
            hasSentRoleChunk = true;
            yield makeChunk({ role: 'assistant', content: '' });
        }

        if (event.type === 'content_block_start') {
            const block = event.content_block || {};
            if (block.type === 'thinking') {
                if (thinkingFormat === 'think_tags' || thinkingFormat === 'both') {
                    inThinkTagBlock = true;
                    yield makeChunk({ content: '<think>\n' });
                }
            } else if (block.type === 'tool_use') {
                if (inThinkTagBlock) {
                    inThinkTagBlock = false;
                    yield makeChunk({ content: '\n</think>\n\n' });
                }
                toolCallIndex++;
                const callId = block.id || `call_${crypto.randomBytes(12).toString('hex')}`;
                if (isLegacyFunctions) {
                    yield makeChunk({
                        function_call: {
                            name: block.name,
                            arguments: ''
                        }
                    });
                } else {
                    const toolCallDelta = {
                        index: toolCallIndex,
                        id: callId,
                        type: 'function',
                        function: {
                            name: block.name,
                            arguments: ''
                        }
                    };
                    if (block.thoughtSignature) {
                        toolCallDelta.thoughtSignature = block.thoughtSignature;
                    }
                    yield makeChunk({
                        tool_calls: [toolCallDelta]
                    });
                }
            } else if (block.type === 'image' && block.source?.data) {
                if (inThinkTagBlock) {
                    inThinkTagBlock = false;
                    yield makeChunk({ content: '\n</think>\n\n' });
                }
                const mime = block.source.media_type || 'image/png';
                yield makeChunk({
                    content: `![image](data:${mime};base64,${block.source.data})`
                });
            }
            continue;
        }

        if (event.type === 'content_block_delta') {
            const delta = event.delta || {};
            if (delta.type === 'thinking_delta' && delta.thinking) {
                accumulatedReasoningText += delta.thinking;
                if (thinkingFormat === 'reasoning_content') {
                    yield makeChunk({
                        reasoning_content: delta.thinking,
                        reasoning: delta.thinking
                    });
                } else if (thinkingFormat === 'think_tags') {
                    if (!inThinkTagBlock) {
                        inThinkTagBlock = true;
                        yield makeChunk({ content: '<think>\n' });
                    }
                    yield makeChunk({ content: delta.thinking });
                } else if (thinkingFormat === 'both') {
                    if (!inThinkTagBlock) {
                        inThinkTagBlock = true;
                        yield makeChunk({ content: '<think>\n' });
                    }
                    yield makeChunk({
                        content: delta.thinking,
                        reasoning_content: delta.thinking,
                        reasoning: delta.thinking
                    });
                }
            } else if (delta.type === 'text_delta' && delta.text !== undefined) {
                if (inThinkTagBlock) {
                    inThinkTagBlock = false;
                    yield makeChunk({ content: '\n</think>\n\n' });
                }
                yield makeChunk({ content: delta.text });
            } else if (delta.type === 'input_json_delta' && delta.partial_json !== undefined) {
                const currentIdx = Math.max(0, toolCallIndex);
                if (isLegacyFunctions) {
                    yield makeChunk({
                        function_call: {
                            arguments: delta.partial_json
                        }
                    });
                } else {
                    yield makeChunk({
                        tool_calls: [
                            {
                                index: currentIdx,
                                function: {
                                    arguments: delta.partial_json
                                }
                            }
                        ]
                    });
                }
            }
            continue;
        }

        if (event.type === 'content_block_stop') {
            if (inThinkTagBlock) {
                inThinkTagBlock = false;
                yield makeChunk({ content: '\n</think>\n\n' });
            }
            continue;
        }

        if (event.type === 'message_delta') {
            if (inThinkTagBlock) {
                inThinkTagBlock = false;
                yield makeChunk({ content: '\n</think>\n\n' });
            }
            if (event.usage) {
                outputTokens = event.usage.output_tokens ?? outputTokens;
                cacheReadTokens = event.usage.cache_read_input_tokens ?? cacheReadTokens;
            }
            const rawStopReason = event.delta?.stop_reason || (toolCallIndex >= 0 ? 'tool_use' : 'end_turn');
            finishReason = mapStopReasonToOpenAI(rawStopReason, isLegacyFunctions);
            yield makeChunk({}, finishReason);
            continue;
        }
    }

    if (includeUsage) {
        const usageObj = buildOpenAIUsage(
            {
                input_tokens: inputTokens,
                output_tokens: outputTokens,
                cache_read_input_tokens: cacheReadTokens
            },
            accumulatedReasoningText
        );
        yield {
            id: completionId,
            object: 'chat.completion.chunk',
            created,
            model: requestedModel,
            system_fingerprint: 'fp_antigravity',
            choices: [],
            usage: usageObj
        };
    }
}

// ============================================================================
// Legacy Completions API (/v1/completions) Converters
// ============================================================================

/**
 * Convert a legacy OpenAI `/v1/completions` request into an internal Anthropic request.
 *
 * @param {Object} compReq - Legacy completions request body
 * @returns {Object} Normalized Anthropic request object
 */
export function convertOpenAICompletionsToAnthropic(compReq) {
    const {
        model,
        prompt,
        suffix,
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop,
        stream,
        thinking,
        reasoning_effort
    } = compReq;

    let promptText = '';
    if (typeof prompt === 'string') {
        promptText = prompt;
    } else if (Array.isArray(prompt)) {
        promptText = prompt.map(p => (typeof p === 'string' ? p : JSON.stringify(p))).join('\n');
    } else if (prompt !== undefined && prompt !== null) {
        promptText = String(prompt);
    }

    if (suffix && typeof suffix === 'string') {
        promptText = `${promptText}${suffix}`;
    }

    return convertOpenAIChatToAnthropic({
        model,
        messages: [{ role: 'user', content: promptText || ' ' }],
        max_tokens: max_tokens ?? 1024,
        temperature,
        top_p,
        top_k,
        stop,
        stream,
        thinking,
        reasoning_effort
    });
}

/**
 * Convert an Anthropic response into a legacy OpenAI `text_completion` object.
 *
 * @param {Object} anthropicResponse - Anthropic response from sendMessage()
 * @param {string} requestedModel - Requested model ID
 * @returns {Object} OpenAI `text_completion` response
 */
export function convertAnthropicToOpenAICompletions(anthropicResponse, requestedModel) {
    const chatRes = convertAnthropicToOpenAIChat(anthropicResponse, requestedModel, {
        thinkingFormat: 'none'
    });
    const text = chatRes.choices[0]?.message?.content || '';
    const finishReason = chatRes.choices[0]?.finish_reason || 'stop';

    return {
        id: chatRes.id.replace(/^chatcmpl-/, 'cmpl-'),
        object: 'text_completion',
        created: chatRes.created,
        model: requestedModel || anthropicResponse.model,
        choices: [
            {
                text,
                index: 0,
                logprobs: null,
                finish_reason: finishReason
            }
        ],
        usage: chatRes.usage
    };
}

/**
 * Stream a legacy OpenAI `text_completion` SSE response from an Anthropic stream.
 *
 * @param {AsyncGenerator<Object>} anthropicStream - Generator from sendMessageStream()
 * @param {string} requestedModel - Requested model ID
 * @param {Object} [options={}]
 * @yields {Object} OpenAI `text_completion` chunk objects
 */
export async function* streamOpenAICompletions(anthropicStream, requestedModel, options = {}) {
    for await (const chatChunk of streamOpenAIChatCompletion(anthropicStream, requestedModel, {
        ...options,
        thinkingFormat: 'none'
    })) {
        const choice = chatChunk.choices?.[0];
        if (!choice && chatChunk.usage) {
            yield {
                ...chatChunk,
                id: chatChunk.id.replace(/^chatcmpl-/, 'cmpl-'),
                object: 'text_completion'
            };
            continue;
        }
        const deltaText = choice?.delta?.content;
        const finishReason = choice?.finish_reason ?? null;
        if (deltaText === undefined && !finishReason) continue;

        yield {
            id: chatChunk.id.replace(/^chatcmpl-/, 'cmpl-'),
            object: 'text_completion',
            created: chatChunk.created,
            model: requestedModel,
            choices: [
                {
                    text: deltaText || '',
                    index: 0,
                    logprobs: null,
                    finish_reason: finishReason
                }
            ]
        };
    }
}
