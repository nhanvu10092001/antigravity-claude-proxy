/**
 * OpenAI Responses API Converter (/v1/responses)
 * Converts between OpenAI's Responses API specification and the internal
 * Anthropic Messages format used by CloudCode handlers.
 */

import crypto from 'crypto';
import { GEMINI_SIGNATURE_CACHE_TTL_MS } from '../constants.js';
import {
    convertOpenAIChatToAnthropic,
    resolveThinkingFromOpenAI
} from './openai-converter.js';

const MAX_CACHED_RESPONSES = 500;
const responseHistoryCache = new Map(); // responseId -> { messages, system, timestamp }

/**
 * Save conversation history for a generated response ID to support `previous_response_id`.
 *
 * @param {string} responseId - Generated `resp_...` ID
 * @param {Array<Object>} anthropicMessages - Conversation messages including the new assistant turn
 * @param {string} [system] - System instructions
 */
export function storeResponseHistory(responseId, anthropicMessages, system) {
    if (!responseId || !Array.isArray(anthropicMessages)) return;

    // Evict oldest entry if at capacity
    if (responseHistoryCache.size >= MAX_CACHED_RESPONSES) {
        const oldestKey = responseHistoryCache.keys().next().value;
        if (oldestKey) responseHistoryCache.delete(oldestKey);
    }

    responseHistoryCache.set(responseId, {
        messages: JSON.parse(JSON.stringify(anthropicMessages)),
        system: system || undefined,
        timestamp: Date.now()
    });
}

/**
 * Retrieve cached conversation history for `previous_response_id`.
 *
 * @param {string} responseId - Previous `resp_...` ID
 * @returns {{ messages: Array<Object>, system?: string } | null}
 */
export function getResponseHistory(responseId) {
    if (!responseId) return null;
    const entry = responseHistoryCache.get(responseId);
    if (!entry) return null;

    if (Date.now() - entry.timestamp > GEMINI_SIGNATURE_CACHE_TTL_MS) {
        responseHistoryCache.delete(responseId);
        return null;
    }

    return {
        messages: JSON.parse(JSON.stringify(entry.messages)),
        system: entry.system
    };
}

/**
 * Clear the response history cache (used in tests).
 */
export function clearResponseHistoryCache() {
    responseHistoryCache.clear();
}

/**
 * Normalize OpenAI Responses API `input` into a list of OpenAI Chat Completions messages.
 *
 * @param {string|Array|Object} input - Responses API `input` parameter
 * @returns {Array<Object>} Array of OpenAI chat messages
 */
export function normalizeResponsesInputToChatMessages(input) {
    if (input === undefined || input === null) {
        return [];
    }

    if (typeof input === 'string') {
        return [{ role: 'user', content: input }];
    }

    if (!Array.isArray(input)) {
        if (typeof input === 'object') {
            return normalizeResponsesInputToChatMessages([input]);
        }
        return [{ role: 'user', content: String(input) }];
    }

    const chatMessages = [];
    let pendingUserParts = [];

    const flushPendingUserParts = () => {
        if (pendingUserParts.length > 0) {
            chatMessages.push({
                role: 'user',
                content: pendingUserParts
            });
            pendingUserParts = [];
        }
    };

    for (const item of input) {
        if (!item) continue;

        if (typeof item === 'string') {
            pendingUserParts.push({ type: 'text', text: item });
            continue;
        }

        const itemType = item.type;

        // Direct content parts at top-level of input array
        if (itemType === 'input_text' || itemType === 'text' || itemType === 'input_image' || itemType === 'image_url' || itemType === 'input_file' || itemType === 'file' || itemType === 'input_audio') {
            pendingUserParts.push(item);
            continue;
        }

        flushPendingUserParts();

        // Reasoning item in Responses input history
        if (itemType === 'reasoning') {
            const summaryText = Array.isArray(item.summary)
                ? item.summary.map(s => s.text || '').filter(Boolean).join('\n')
                : (item.text || '');
            if (summaryText) {
                const lastMsg = chatMessages[chatMessages.length - 1];
                if (lastMsg && lastMsg.role === 'assistant' && !lastMsg.reasoning_content) {
                    lastMsg.reasoning_content = summaryText;
                    if (item.encrypted_content) {
                        lastMsg.signature = item.encrypted_content;
                    }
                } else {
                    chatMessages.push({
                        role: 'assistant',
                        content: '',
                        reasoning_content: summaryText,
                        ...(item.encrypted_content ? { signature: item.encrypted_content } : {})
                    });
                }
            }
            continue;
        }

        // Function call item from assistant
        if (itemType === 'function_call') {
            const callId = item.call_id || item.id || `call_${crypto.randomBytes(8).toString('hex')}`;
            const toolCallObj = {
                id: callId,
                type: 'function',
                function: {
                    name: item.name,
                    arguments: typeof item.arguments === 'string'
                        ? item.arguments
                        : JSON.stringify(item.arguments || {})
                }
            };

            const lastMsg = chatMessages[chatMessages.length - 1];
            if (lastMsg && lastMsg.role === 'assistant') {
                lastMsg.tool_calls = lastMsg.tool_calls || [];
                lastMsg.tool_calls.push(toolCallObj);
            } else {
                chatMessages.push({
                    role: 'assistant',
                    content: null,
                    tool_calls: [toolCallObj]
                });
            }
            continue;
        }

        // Function call output item from tool execution
        if (itemType === 'function_call_output') {
            const callId = item.call_id || item.id || 'unknown';
            const outputVal = typeof item.output === 'string'
                ? item.output
                : JSON.stringify(item.output ?? '');
            chatMessages.push({
                role: 'tool',
                tool_call_id: callId,
                content: outputVal
            });
            continue;
        }

        // Message item ({ type: 'message', role, content } or { role, content })
        if (itemType === 'message' || item.role) {
            chatMessages.push({
                role: item.role || 'user',
                content: item.content ?? '',
                ...(item.tool_calls ? { tool_calls: item.tool_calls } : {}),
                ...(item.tool_call_id ? { tool_call_id: item.tool_call_id } : {}),
                ...(item.reasoning_content ? { reasoning_content: item.reasoning_content } : {})
            });
            continue;
        }
    }

    flushPendingUserParts();
    return chatMessages;
}

/**
 * Normalize Responses API `text.format` into Chat Completions `response_format`.
 *
 * @param {Object} textConfig - Responses API `text` parameter
 * @param {Object} [explicitResponseFormat] - Fallback explicit `response_format`
 * @returns {Object|undefined} Normalized `response_format`
 */
function normalizeResponsesTextFormat(textConfig, explicitResponseFormat) {
    if (explicitResponseFormat && typeof explicitResponseFormat === 'object') {
        return explicitResponseFormat;
    }
    const fmt = textConfig?.format;
    if (!fmt || typeof fmt !== 'object') return undefined;

    if (fmt.type === 'json_object') {
        return { type: 'json_object' };
    }
    if (fmt.type === 'json_schema') {
        return {
            type: 'json_schema',
            json_schema: fmt.json_schema || {
                name: fmt.name || 'response_schema',
                description: fmt.description,
                schema: fmt.schema,
                strict: fmt.strict
            }
        };
    }
    return undefined;
}

/**
 * Convert an OpenAI Responses API request into an internal Anthropic Messages request.
 *
 * @param {Object} responsesReq - OpenAI `/v1/responses` request body
 * @returns {Object} Normalized Anthropic request
 */
export function convertOpenAIResponsesToAnthropic(responsesReq) {
    const {
        model,
        input,
        messages,
        instructions,
        previous_response_id,
        tools,
        tool_choice,
        parallel_tool_calls,
        reasoning,
        reasoning_effort,
        thinking,
        text,
        response_format,
        max_output_tokens,
        max_tokens,
        max_completion_tokens,
        temperature,
        top_p,
        top_k,
        stop,
        stream
    } = responsesReq;

    const chatMessages = Array.isArray(messages) && messages.length > 0
        ? messages
        : normalizeResponsesInputToChatMessages(input);

    const normalizedResponseFormat = normalizeResponsesTextFormat(text, response_format);

    const anthropicReq = convertOpenAIChatToAnthropic({
        model,
        messages: chatMessages,
        tools,
        tool_choice,
        parallel_tool_calls,
        reasoning,
        reasoning_effort,
        thinking,
        response_format: normalizedResponseFormat,
        max_completion_tokens: max_output_tokens ?? max_completion_tokens ?? max_tokens ?? 4096,
        temperature,
        top_p,
        top_k,
        stop,
        stream
    });

    // Prepend previous_response_id history if available
    if (previous_response_id) {
        const previousHistory = getResponseHistory(previous_response_id);
        if (previousHistory && Array.isArray(previousHistory.messages)) {
            anthropicReq.messages = [
                ...previousHistory.messages,
                ...anthropicReq.messages
            ];
            if (previousHistory.system && !anthropicReq.system) {
                anthropicReq.system = previousHistory.system;
            }
        }
    }

    // Apply `instructions` as system prompt
    if (instructions && typeof instructions === 'string' && instructions.trim()) {
        anthropicReq.system = anthropicReq.system
            ? `${instructions.trim()}\n\n${anthropicReq.system}`
            : instructions.trim();
    }

    // Re-ensure thinking config if `reasoning` was passed
    const resolvedThinking = resolveThinkingFromOpenAI(responsesReq);
    if (resolvedThinking !== undefined) {
        anthropicReq.thinking = resolvedThinking;
    }

    if (anthropicReq.messages.length === 0) {
        anthropicReq.messages.push({
            role: 'user',
            content: [{ type: 'text', text: '' }]
        });
    }

    return anthropicReq;
}

/**
 * Build OpenAI Responses API `usage` object from Anthropic usage metadata.
 *
 * @param {Object} anthropicUsage - Anthropic usage metadata
 * @param {string} [reasoningText=''] - Accumulated thinking text
 * @returns {Object} OpenAI Responses API usage object
 */
export function buildOpenAIResponsesUsage(anthropicUsage = {}, reasoningText = '') {
    const inputTokens = anthropicUsage.input_tokens || 0;
    const cachedTokens = anthropicUsage.cache_read_input_tokens || 0;
    const totalInput = inputTokens + cachedTokens;
    const outputTokens = anthropicUsage.output_tokens || 0;
    const reasoningTokens = reasoningText
        ? Math.min(outputTokens || Math.ceil(reasoningText.length / 4), Math.ceil(reasoningText.length / 4))
        : 0;

    return {
        input_tokens: totalInput,
        input_tokens_details: {
            cached_tokens: cachedTokens
        },
        output_tokens: outputTokens,
        output_tokens_details: {
            reasoning_tokens: reasoningTokens
        },
        total_tokens: totalInput + outputTokens
    };
}

/**
 * Convert an Anthropic Messages response to an OpenAI Responses API (`object: "response"`) payload.
 *
 * @param {Object} anthropicResponse - Anthropic response from sendMessage()
 * @param {string} requestedModel - Requested model ID
 * @param {Object} [options={}] - Additional context (e.g. anthropicRequest for stateful caching)
 * @returns {Object} OpenAI `response` object
 */
export function convertAnthropicToOpenAIResponses(anthropicResponse, requestedModel, options = {}) {
    const rawId = anthropicResponse.id
        ? anthropicResponse.id.replace(/^msg_/, '')
        : crypto.randomBytes(12).toString('hex');
    const responseId = `resp_${rawId}`;
    const createdAt = Math.floor(Date.now() / 1000);

    const contentBlocks = Array.isArray(anthropicResponse.content) ? anthropicResponse.content : [];
    const outputItems = [];
    const outputTextParts = [];
    let fullReasoningText = '';

    // 1. Collect thinking blocks into a reasoning output item
    const thinkingBlocks = contentBlocks.filter(b => b && b.type === 'thinking' && b.thinking);
    if (thinkingBlocks.length > 0) {
        fullReasoningText = thinkingBlocks.map(b => b.thinking).join('\n\n');
        const lastSignature = thinkingBlocks[thinkingBlocks.length - 1]?.signature || undefined;
        const reasoningItem = {
            id: `rs_${crypto.randomBytes(10).toString('hex')}`,
            type: 'reasoning',
            status: 'completed',
            summary: thinkingBlocks.map(b => ({
                type: 'summary_text',
                text: b.thinking
            }))
        };
        if (lastSignature) {
            reasoningItem.encrypted_content = lastSignature;
        }
        outputItems.push(reasoningItem);
    }

    // 2. Collect text blocks into a message output item
    const textBlocks = contentBlocks.filter(b => b && b.type === 'text' && b.text !== undefined);
    const hasToolUse = contentBlocks.some(b => b && b.type === 'tool_use');
    if (textBlocks.length > 0 || !hasToolUse) {
        const messageContent = textBlocks.map(b => {
            outputTextParts.push(b.text);
            return {
                type: 'output_text',
                text: b.text,
                annotations: []
            };
        });

        if (messageContent.length === 0) {
            messageContent.push({
                type: 'output_text',
                text: '',
                annotations: []
            });
        }

        outputItems.push({
            id: `msg_${crypto.randomBytes(10).toString('hex')}`,
            type: 'message',
            status: 'completed',
            role: 'assistant',
            content: messageContent
        });
    }

    // 3. Collect tool_use blocks into function_call output items
    for (const block of contentBlocks) {
        if (!block || block.type !== 'tool_use') continue;
        const callId = block.id || `call_${crypto.randomBytes(10).toString('hex')}`;
        const argsStr = typeof block.input === 'string'
            ? block.input
            : JSON.stringify(block.input || {});
        outputItems.push({
            id: `fc_${crypto.randomBytes(10).toString('hex')}`,
            type: 'function_call',
            status: 'completed',
            call_id: callId,
            name: block.name,
            arguments: argsStr
        });
    }

    // Save conversation history for `previous_response_id` chaining
    if (options.anthropicRequest?.messages) {
        const updatedHistory = [
            ...options.anthropicRequest.messages,
            {
                role: 'assistant',
                content: contentBlocks
            }
        ];
        storeResponseHistory(responseId, updatedHistory, options.anthropicRequest.system);
    }

    const isIncomplete = anthropicResponse.stop_reason === 'max_tokens';

    return {
        id: responseId,
        object: 'response',
        created_at: createdAt,
        status: isIncomplete ? 'incomplete' : 'completed',
        error: null,
        incomplete_details: isIncomplete ? { reason: 'max_output_tokens' } : null,
        instructions: options.anthropicRequest?.system || null,
        max_output_tokens: options.anthropicRequest?.max_tokens || null,
        model: requestedModel || anthropicResponse.model,
        output: outputItems,
        output_text: outputTextParts.join(''),
        parallel_tool_calls: true,
        previous_response_id: options.previousResponseId || null,
        temperature: options.anthropicRequest?.temperature ?? 1,
        top_p: options.anthropicRequest?.top_p ?? 1,
        usage: buildOpenAIResponsesUsage(anthropicResponse.usage, fullReasoningText)
    };
}

/**
 * Transform an Anthropic SSE event stream into OpenAI Responses API SSE events.
 *
 * @param {AsyncGenerator<Object>} anthropicStream - Generator from sendMessageStream()
 * @param {string} requestedModel - Requested model ID
 * @param {Object} [options={}] - Request context for history caching
 * @yields {{ event: string, data: Object }} OpenAI Responses SSE event objects
 */
export async function* streamOpenAIResponses(anthropicStream, requestedModel, options = {}) {
    let responseId = `resp_${crypto.randomBytes(12).toString('hex')}`;
    const createdAt = Math.floor(Date.now() / 1000);
    let sequenceNumber = 0;
    let hasEmittedCreated = false;

    const outputItems = [];
    const anthropicHistoryBlocks = [];
    let currentOutputIndex = -1;
    let currentItem = null;
    let currentAnthropicBlock = null;
    let fullOutputText = '';
    let fullReasoningText = '';
    let inputTokens = 0;
    let outputTokens = 0;
    let cacheReadTokens = 0;
    let stopReason = 'end_turn';

    const buildBaseResponse = (status = 'in_progress', usage = null) => ({
        id: responseId,
        object: 'response',
        created_at: createdAt,
        status,
        error: null,
        incomplete_details: status === 'incomplete' ? { reason: 'max_output_tokens' } : null,
        instructions: options.anthropicRequest?.system || null,
        max_output_tokens: options.anthropicRequest?.max_tokens || null,
        model: requestedModel,
        output: status === 'in_progress' ? [] : outputItems,
        output_text: status === 'in_progress' ? '' : fullOutputText,
        parallel_tool_calls: true,
        previous_response_id: options.previousResponseId || null,
        temperature: options.anthropicRequest?.temperature ?? 1,
        top_p: options.anthropicRequest?.top_p ?? 1,
        usage
    });

    const emitCreatedAndInProgress = function* () {
        if (hasEmittedCreated) return;
        hasEmittedCreated = true;
        const base = buildBaseResponse('in_progress', null);
        yield {
            event: 'response.created',
            data: {
                type: 'response.created',
                sequence_number: sequenceNumber++,
                response: base
            }
        };
        yield {
            event: 'response.in_progress',
            data: {
                type: 'response.in_progress',
                sequence_number: sequenceNumber++,
                response: base
            }
        };
    };

    for await (const ev of anthropicStream) {
        if (!ev || typeof ev !== 'object') continue;

        if (ev.type === 'message_start') {
            if (ev.message?.id) {
                responseId = `resp_${ev.message.id.replace(/^msg_/, '')}`;
            }
            if (ev.message?.usage) {
                inputTokens = ev.message.usage.input_tokens || 0;
                cacheReadTokens = ev.message.usage.cache_read_input_tokens || 0;
            }
            yield* emitCreatedAndInProgress();
            continue;
        }

        yield* emitCreatedAndInProgress();

        if (ev.type === 'content_block_start') {
            const block = ev.content_block || {};
            currentOutputIndex++;

            if (block.type === 'thinking') {
                currentItem = {
                    id: `rs_${crypto.randomBytes(10).toString('hex')}`,
                    type: 'reasoning',
                    status: 'in_progress',
                    summary: [{ type: 'summary_text', text: '' }]
                };
                currentAnthropicBlock = { type: 'thinking', thinking: '', signature: '' };
                yield {
                    event: 'response.output_item.added',
                    data: {
                        type: 'response.output_item.added',
                        sequence_number: sequenceNumber++,
                        output_index: currentOutputIndex,
                        item: { ...currentItem, summary: [] }
                    }
                };
                yield {
                    event: 'response.reasoning_summary_part.added',
                    data: {
                        type: 'response.reasoning_summary_part.added',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        summary_index: 0,
                        part: { type: 'summary_text', text: '' }
                    }
                };
            } else if (block.type === 'text') {
                currentItem = {
                    id: `msg_${crypto.randomBytes(10).toString('hex')}`,
                    type: 'message',
                    status: 'in_progress',
                    role: 'assistant',
                    content: [{ type: 'output_text', text: '', annotations: [] }]
                };
                currentAnthropicBlock = { type: 'text', text: '' };
                yield {
                    event: 'response.output_item.added',
                    data: {
                        type: 'response.output_item.added',
                        sequence_number: sequenceNumber++,
                        output_index: currentOutputIndex,
                        item: { ...currentItem, content: [] }
                    }
                };
                yield {
                    event: 'response.content_part.added',
                    data: {
                        type: 'response.content_part.added',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        content_index: 0,
                        part: { type: 'output_text', text: '', annotations: [] }
                    }
                };
            } else if (block.type === 'tool_use') {
                const callId = block.id || `call_${crypto.randomBytes(10).toString('hex')}`;
                currentItem = {
                    id: `fc_${crypto.randomBytes(10).toString('hex')}`,
                    type: 'function_call',
                    status: 'in_progress',
                    call_id: callId,
                    name: block.name,
                    arguments: ''
                };
                currentAnthropicBlock = {
                    type: 'tool_use',
                    id: callId,
                    name: block.name,
                    input: {},
                    ...(block.thoughtSignature ? { thoughtSignature: block.thoughtSignature } : {})
                };
                yield {
                    event: 'response.output_item.added',
                    data: {
                        type: 'response.output_item.added',
                        sequence_number: sequenceNumber++,
                        output_index: currentOutputIndex,
                        item: { ...currentItem }
                    }
                };
            }
            continue;
        }

        if (ev.type === 'content_block_delta' && currentItem) {
            const delta = ev.delta || {};
            if (delta.type === 'thinking_delta' && delta.thinking) {
                currentItem.summary[0].text += delta.thinking;
                fullReasoningText += delta.thinking;
                if (currentAnthropicBlock) currentAnthropicBlock.thinking += delta.thinking;
                yield {
                    event: 'response.reasoning_summary_text.delta',
                    data: {
                        type: 'response.reasoning_summary_text.delta',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        summary_index: 0,
                        delta: delta.thinking
                    }
                };
            } else if (delta.type === 'signature_delta' && delta.signature) {
                if (currentAnthropicBlock) currentAnthropicBlock.signature = delta.signature;
                currentItem.encrypted_content = delta.signature;
            } else if (delta.type === 'text_delta' && delta.text !== undefined) {
                currentItem.content[0].text += delta.text;
                fullOutputText += delta.text;
                if (currentAnthropicBlock) currentAnthropicBlock.text += delta.text;
                yield {
                    event: 'response.output_text.delta',
                    data: {
                        type: 'response.output_text.delta',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        content_index: 0,
                        delta: delta.text
                    }
                };
            } else if (delta.type === 'input_json_delta' && delta.partial_json !== undefined) {
                currentItem.arguments += delta.partial_json;
                yield {
                    event: 'response.function_call_arguments.delta',
                    data: {
                        type: 'response.function_call_arguments.delta',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        delta: delta.partial_json
                    }
                };
            }
            continue;
        }

        if (ev.type === 'content_block_stop' && currentItem) {
            currentItem.status = 'completed';

            if (currentItem.type === 'reasoning') {
                const text = currentItem.summary[0]?.text || '';
                yield {
                    event: 'response.reasoning_summary_text.done',
                    data: {
                        type: 'response.reasoning_summary_text.done',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        summary_index: 0,
                        text
                    }
                };
                yield {
                    event: 'response.reasoning_summary_part.done',
                    data: {
                        type: 'response.reasoning_summary_part.done',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        summary_index: 0,
                        part: currentItem.summary[0]
                    }
                };
            } else if (currentItem.type === 'message') {
                const text = currentItem.content[0]?.text || '';
                yield {
                    event: 'response.output_text.done',
                    data: {
                        type: 'response.output_text.done',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        content_index: 0,
                        text
                    }
                };
                yield {
                    event: 'response.content_part.done',
                    data: {
                        type: 'response.content_part.done',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        content_index: 0,
                        part: currentItem.content[0]
                    }
                };
            } else if (currentItem.type === 'function_call') {
                if (currentAnthropicBlock) {
                    try {
                        currentAnthropicBlock.input = JSON.parse(currentItem.arguments || '{}');
                    } catch {
                        currentAnthropicBlock.input = {};
                    }
                }
                yield {
                    event: 'response.function_call_arguments.done',
                    data: {
                        type: 'response.function_call_arguments.done',
                        sequence_number: sequenceNumber++,
                        item_id: currentItem.id,
                        output_index: currentOutputIndex,
                        arguments: currentItem.arguments
                    }
                };
            }

            yield {
                event: 'response.output_item.done',
                data: {
                    type: 'response.output_item.done',
                    sequence_number: sequenceNumber++,
                    output_index: currentOutputIndex,
                    item: currentItem
                }
            };

            outputItems.push(currentItem);
            if (currentAnthropicBlock) {
                anthropicHistoryBlocks.push(currentAnthropicBlock);
            }
            currentItem = null;
            currentAnthropicBlock = null;
            continue;
        }

        if (ev.type === 'message_delta') {
            if (ev.usage) {
                outputTokens = ev.usage.output_tokens ?? outputTokens;
                cacheReadTokens = ev.usage.cache_read_input_tokens ?? cacheReadTokens;
            }
            if (ev.delta?.stop_reason) {
                stopReason = ev.delta.stop_reason;
            }
        }
    }

    // Store conversation history for `previous_response_id`
    if (options.anthropicRequest?.messages) {
        const updatedHistory = [
            ...options.anthropicRequest.messages,
            {
                role: 'assistant',
                content: anthropicHistoryBlocks
            }
        ];
        storeResponseHistory(responseId, updatedHistory, options.anthropicRequest.system);
    }

    const finalStatus = stopReason === 'max_tokens' ? 'incomplete' : 'completed';
    const finalUsage = buildOpenAIResponsesUsage(
        {
            input_tokens: inputTokens,
            output_tokens: outputTokens,
            cache_read_input_tokens: cacheReadTokens
        },
        fullReasoningText
    );
    const completedResponse = buildBaseResponse(finalStatus, finalUsage);

    yield {
        event: finalStatus === 'incomplete' ? 'response.incomplete' : 'response.completed',
        data: {
            type: finalStatus === 'incomplete' ? 'response.incomplete' : 'response.completed',
            sequence_number: sequenceNumber++,
            response: completedResponse
        }
    };
}
