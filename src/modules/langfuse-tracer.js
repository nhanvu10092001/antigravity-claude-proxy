/**
 * Langfuse Tracing Module for Antigravity Claude Proxy
 *
 * Captures every Anthropic (/v1/messages) and OpenAI-compatible
 * (/v1/chat/completions, /v1/responses, /v1/completions) request and response,
 * including:
 *   - Full raw system prompt sent by Claude Code (before identity/header scrubbing)
 *   - Scrubbed system prompt & full message history
 *   - Tool definitions & tool_choice
 *   - Thinking / reasoning blocks, text output, and tool_use calls
 *   - Token usage (input, output, cache_read) and Time-To-First-Token (TTFT)
 *   - Session grouping per conversation
 *
 * Uses Langfuse's native Batch Ingestion API (/api/public/ingestion) with
 * non-blocking background flushes so streaming latency is completely unaffected.
 */

import crypto from 'node:crypto';
import { config } from '../config.js';
import { logger } from '../utils/logger.js';
import { deriveSessionId } from '../cloudcode/session-manager.js';

/**
 * Resolve Langfuse configuration from environment variables or config.json.
 */
export function getLangfuseConfig() {
    const lfConfig = config?.langfuse || {};
    const enabledEnv = process.env.LANGFUSE_ENABLED;
    const publicKey = process.env.LANGFUSE_PUBLIC_KEY || lfConfig.publicKey || 'pk-lf-antigravity-local';
    const secretKey = process.env.LANGFUSE_SECRET_KEY || lfConfig.secretKey || 'sk-lf-antigravity-local';
    const baseUrl = (process.env.LANGFUSE_BASEURL || process.env.LANGFUSE_HOST || lfConfig.baseUrl || 'http://localhost:3030').replace(/\/+$/, '');

    const enabled = enabledEnv !== undefined
        ? enabledEnv === 'true' || enabledEnv === '1'
        : (lfConfig.enabled !== undefined ? Boolean(lfConfig.enabled) : true);

    return {
        enabled: Boolean(enabled && publicKey && secretKey && baseUrl),
        publicKey,
        secretKey,
        baseUrl
    };
}

// Track active conversation chains so that every turn in a multi-turn thread
// (including subagent calls or turns after account rotation) maps to the EXACT
// same Langfuse sessionId and traceId.
const activeThreadMap = new Map(); // fingerprint -> { sessionId, traceId, updatedAt }
const MAX_ACTIVE_THREADS = 2000;

function rememberThread(fingerprint, sessionId, traceId) {
    if (!fingerprint) return;
    if (activeThreadMap.has(fingerprint)) activeThreadMap.delete(fingerprint);
    activeThreadMap.set(fingerprint, { sessionId, traceId, updatedAt: Date.now() });
    while (activeThreadMap.size > MAX_ACTIVE_THREADS) {
        const oldest = activeThreadMap.keys().next().value;
        if (oldest === undefined) break;
        activeThreadMap.delete(oldest);
    }
}

/**
 * Extract plain text from a message content (string or content blocks array).
 */
function messageToKeyText(msg) {
    if (!msg) return '';
    const c = msg.content;
    if (typeof c === 'string') return c.trim();
    if (Array.isArray(c)) {
        return c
            .map(b => {
                if (!b) return '';
                if (b.type === 'text') return b.text || '';
                if (b.type === 'tool_use') return `tool_use:${b.id || ''}:${b.name || ''}`;
                if (b.type === 'tool_result') return `tool_result:${b.tool_use_id || ''}`;
                return b.type || '';
            })
            .filter(Boolean)
            .join('|')
            .trim();
    }
    return '';
}

/**
 * Extract the native Claude Code session_id from req.body.metadata.user_id
 * or request headers when available, or fall back to an account-agnostic
 * conversation fingerprint across turns.
 *
 * Returns BOTH:
 * - `sessionId`: The thread/session identifier in Langfuse
 * - `traceId`: A deterministic trace ID per thread so every turn/tool-loop in
 *   the same thread is grouped into the same trace (or same session)
 */
export function resolveThreadSession(anthropicRequest, traceContext = {}) {
    // 1. Check explicit headers or metadata.session_id
    const explicitHeaderSession =
        traceContext.headers?.['x-claude-code-session-id'] ||
        traceContext.headers?.['x-session-id'] ||
        traceContext.headers?.['x-thread-id'] ||
        traceContext.clientMetadata?.session_id ||
        traceContext.clientMetadata?.sessionId;

    if (explicitHeaderSession && typeof explicitHeaderSession === 'string') {
        const sid = explicitHeaderSession.trim();
        return {
            sessionId: sid,
            traceId: deriveUuidFromSeed(`trace:${sid}`),
            source: 'header'
        };
    }

    // 2. Check Claude Code's `metadata.user_id` (JSON string or `_session_<uuid>` format)
    const rawUserId = traceContext.clientMetadata?.user_id || anthropicRequest?.metadata?.user_id;
    if (typeof rawUserId === 'string' && rawUserId.trim()) {
        const trimmed = rawUserId.trim();
        if (trimmed.startsWith('{')) {
            try {
                const parsed = JSON.parse(trimmed);
                const sid = parsed.session_id || parsed.parent_session_id || parsed.sessionId;
                if (sid) {
                    return {
                        sessionId: String(sid),
                        traceId: deriveUuidFromSeed(`trace:${sid}`),
                        userId: parsed.device_id || parsed.account_uuid || undefined,
                        source: 'claude-metadata-json'
                    };
                }
            } catch { /* ignore */ }
        }
        const sessionMatch = trimmed.match(/session[_-]([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i);
        if (sessionMatch) {
            const sid = sessionMatch[1];
            return {
                sessionId: sid,
                traceId: deriveUuidFromSeed(`trace:${sid}`),
                source: 'claude-metadata-regex'
            };
        }
    }

    // 3. Account-agnostic conversation history matching:
    // Hash the first user message (independent of which Google account is selected by round-robin!).
    // Also check prefix hashes in activeThreadMap so even if the conversation compacts,
    // we link it to the existing thread session.
    const msgs = Array.isArray(anthropicRequest?.messages) ? anthropicRequest.messages : [];
    if (msgs.length > 0) {
        const firstUserMsg = msgs.find(m => m?.role === 'user');
        const firstUserText = messageToKeyText(firstUserMsg);
        if (firstUserText) {
            const baseSeed = `thread-first-msg:${firstUserText}`;
            const sessionId = `thread-${deriveUuidFromSeed(baseSeed)}`;
            const traceId = deriveUuidFromSeed(`trace:${sessionId}`);
            return {
                sessionId,
                traceId,
                source: 'first-user-message'
            };
        }
    }

    // 4. Fallback
    const fallbackSid = deriveSessionId(anthropicRequest, 'claude-code');
    return {
        sessionId: fallbackSid,
        traceId: deriveUuidFromSeed(`trace:${fallbackSid}`),
        source: 'fallback'
    };
}

function deriveUuidFromSeed(seed) {
    const hash = crypto.createHash('sha256').update(String(seed)).digest('hex');
    return `${hash.slice(0, 8)}-${hash.slice(8, 12)}-4${hash.slice(13, 16)}-a${hash.slice(17, 20)}-${hash.slice(20, 32)}`;
}

/**
 * Extract readable system prompt text and structured blocks from Anthropic `system` field.
 * @param {string|Array|undefined} system
 * @returns {{ text: string, blocks: Array }}
 */
function formatSystemPrompt(system) {
    if (!system) return { text: '', blocks: [] };
    if (typeof system === 'string') {
        return { text: system, blocks: [{ type: 'text', text: system }] };
    }
    if (Array.isArray(system)) {
        const text = system
            .map(b => (typeof b === 'string' ? b : b?.text || JSON.stringify(b)))
            .join('\n\n---\n\n');
        return { text, blocks: system };
    }
    return { text: JSON.stringify(system), blocks: [system] };
}

/**
 * Build a clean chat-style input representation for Langfuse UI so the
 * System Prompt, Conversation Messages, and Tools are easy to inspect.
 */
function buildTraceInput(anthropicRequest, traceContext = {}) {
    const { text: systemText, blocks: systemBlocks } = formatSystemPrompt(anthropicRequest.system);
    const messages = [];

    if (systemText) {
        messages.push({
            role: 'system',
            content: systemText
        });
    }

    for (const msg of anthropicRequest.messages || []) {
        messages.push({
            role: msg.role,
            content: msg.content
        });
    }

    return {
        messages,
        systemPromptRaw: systemText || null,
        systemPromptBlocks: systemBlocks.length > 0 ? systemBlocks : undefined,
        tools: Array.isArray(anthropicRequest.tools) && anthropicRequest.tools.length > 0
            ? anthropicRequest.tools.map(t => ({
                name: t.name || t.function?.name || t.type,
                description: t.description || t.function?.description,
                input_schema: t.input_schema || t.function?.parameters || t.parameters
            }))
            : undefined,
        tool_choice: anthropicRequest.tool_choice,
        thinking: anthropicRequest.thinking,
        rawRequest: traceContext.rawClientBody || undefined
    };
}

/**
 * Format an Anthropic response content array into a structured Langfuse output object.
 */
function buildTraceOutput(contentBlocks, stopReason) {
    if (!Array.isArray(contentBlocks)) {
        return { role: 'assistant', content: contentBlocks, stop_reason: stopReason };
    }

    const thinkingBlocks = contentBlocks.filter(b => b?.type === 'thinking');
    const textBlocks = contentBlocks.filter(b => b?.type === 'text');
    const toolUseBlocks = contentBlocks.filter(b => b?.type === 'tool_use' || b?.type === 'server_tool_use');

    const combinedText = textBlocks.map(b => b.text || '').join('');
    const combinedThinking = thinkingBlocks.map(b => b.thinking || '').join('\n\n');

    return {
        role: 'assistant',
        content: combinedText || (toolUseBlocks.length > 0 ? `[Tool Call: ${toolUseBlocks.map(t => t.name).join(', ')}]` : ''),
        thinking: combinedThinking || undefined,
        tool_calls: toolUseBlocks.length > 0
            ? toolUseBlocks.map(t => ({
                id: t.id,
                name: t.name,
                input: t.input
            }))
            : undefined,
        blocks: contentBlocks,
        stop_reason: stopReason || 'end_turn'
    };
}

/**
 * Send a batch of ingestion events to Langfuse asynchronously.
 * Never throws or blocks request execution.
 *
 * @param {Array<Object>} batch
 */
export async function sendLangfuseBatch(batch) {
    const lf = getLangfuseConfig();
    if (!lf.enabled || !Array.isArray(batch) || batch.length === 0) return;

    const auth = Buffer.from(`${lf.publicKey}:${lf.secretKey}`).toString('base64');
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);

    try {
        const res = await fetch(`${lf.baseUrl}/api/public/ingestion`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Basic ${auth}`
            },
            body: JSON.stringify({
                batch,
                metadata: {
                    sdk_integration: 'antigravity-claude-proxy',
                    sdk_name: 'antigravity-langfuse-tracer',
                    sdk_version: '1.0.0'
                }
            }),
            signal: controller.signal
        });

        if (!res.ok && res.status >= 400) {
            const errText = await res.text().catch(() => '');
            logger.debug(`[Langfuse] Ingestion returned HTTP ${res.status}: ${errText.slice(0, 200)}`);
        }
    } catch (err) {
        logger.debug(`[Langfuse] Failed to send trace batch to ${lf.baseUrl}: ${err.message}`);
    } finally {
        clearTimeout(timer);
    }
}

/**
 * Record a completed (or failed) LLM generation trace to Langfuse.
 */
export function recordLangfuseGeneration({
    anthropicRequest,
    response,
    error,
    startTimeMs,
    firstTokenTimeMs,
    endTimeMs,
    traceContext = {}
}) {
    const lf = getLangfuseConfig();
    if (!lf.enabled) return;

    try {
        const resolvedThread = resolveThreadSession(anthropicRequest, traceContext);
        const sessionId = resolvedThread.sessionId;
        // Group all turns of the same thread into the same Trace (as sequential Generations)
        // AND under the same Langfuse Session!
        const traceId = traceContext.traceId || resolvedThread.traceId;
        const generationId = crypto.randomUUID();
        const startIso = new Date(startTimeMs || Date.now()).toISOString();
        const endIso = new Date(endTimeMs || Date.now()).toISOString();
        const completionStartIso = firstTokenTimeMs ? new Date(firstTokenTimeMs).toISOString() : undefined;

        const requestedModel = traceContext.rawModel || anthropicRequest.model || 'unknown';
        const actualModel = response?.model || anthropicRequest.model || requestedModel;
        const endpoint = traceContext.endpoint || '/v1/messages';
        const { text: systemPromptText } = formatSystemPrompt(anthropicRequest.system);

        const traceInput = buildTraceInput(anthropicRequest, traceContext);
        const traceOutput = error
            ? { error: error.message || String(error) }
            : buildTraceOutput(response?.content, response?.stop_reason);

        const usage = response?.usage || {};
        const inputTokens = (usage.input_tokens || 0) + (usage.cache_read_input_tokens || 0) + (usage.cache_creation_input_tokens || 0);
        const outputTokens = usage.output_tokens || 0;
        const msgCount = Array.isArray(anthropicRequest.messages) ? anthropicRequest.messages.length : 0;

        const metadata = {
            endpoint,
            sessionId,
            sessionSource: resolvedThread.source,
            requestedModel,
            actualModel,
            accountEmail: traceContext.accountEmail || undefined,
            stream: Boolean(anthropicRequest.stream),
            userAgent: traceContext.userAgent || undefined,
            systemPromptLength: systemPromptText ? systemPromptText.length : 0,
            hasSystemPrompt: Boolean(systemPromptText),
            toolCount: Array.isArray(anthropicRequest.tools) ? anthropicRequest.tools.length : 0,
            messageCount: msgCount,
            cacheReadInputTokens: usage.cache_read_input_tokens || 0,
            unCachedInputTokens: usage.input_tokens || 0,
            ttftMs: firstTokenTimeMs && startTimeMs ? (firstTokenTimeMs - startTimeMs) : undefined,
            latencyMs: (endTimeMs || Date.now()) - (startTimeMs || Date.now())
        };

        const tags = [
            endpoint.replace(/^\//, ''),
            `model:${actualModel}`,
            `session:${sessionId.slice(0, 16)}`,
            anthropicRequest.stream ? 'stream' : 'sync'
        ];
        if (requestedModel !== actualModel) {
            tags.push(`alias:${requestedModel}`);
        }
        if (systemPromptText) {
            tags.push('has-system-prompt');
        }
        if (error) {
            tags.push('error');
        }

        const batch = [
            {
                id: crypto.randomUUID(),
                type: 'trace-create',
                timestamp: startIso,
                body: {
                    id: traceId,
                    timestamp: startIso,
                    name: `Thread ${sessionId.slice(0, 8)} (${requestedModel})`,
                    sessionId,
                    userId: resolvedThread.userId || traceContext.accountEmail || 'claude-code-user',
                    input: traceInput,
                    output: traceOutput,
                    metadata,
                    tags
                }
            },
            {
                id: crypto.randomUUID(),
                type: 'generation-create',
                timestamp: endIso,
                body: {
                    id: generationId,
                    traceId,
                    name: `Turn #${Math.ceil(msgCount / 2)} - ${actualModel}`,
                    startTime: startIso,
                    endTime: endIso,
                    completionStartTime: completionStartIso,
                    model: actualModel,
                    modelParameters: {
                        max_tokens: anthropicRequest.max_tokens ?? null,
                        temperature: anthropicRequest.temperature ?? null,
                        top_p: anthropicRequest.top_p ?? null,
                        top_k: anthropicRequest.top_k ?? null,
                        thinking: anthropicRequest.thinking ? JSON.stringify(anthropicRequest.thinking) : null
                    },
                    input: traceInput,
                    output: traceOutput,
                    usage: {
                        input: inputTokens,
                        output: outputTokens,
                        total: inputTokens + outputTokens,
                        unit: 'TOKENS'
                    },
                    metadata,
                    level: error ? 'ERROR' : 'DEFAULT',
                    statusMessage: error ? (error.message || String(error)) : undefined
                }
            }
        ];

        // Fire and forget
        sendLangfuseBatch(batch).catch(() => {});
    } catch (err) {
        logger.debug(`[Langfuse] Error building trace payload: ${err.message}`);
    }
}

/**
 * Wrap an Anthropic SSE event async generator to accumulate the full response
 * (thinking blocks, text, tool_use calls, and token usage) and send the trace
 * to Langfuse when the stream completes or errors.
 *
 * @param {AsyncGenerator<Object>} generator - Raw sendMessageStream generator
 * @param {Object} anthropicRequest - Request object
 * @param {Object} [traceContext] - Metadata (endpoint, rawModel, userAgent, etc.)
 * @returns {AsyncGenerator<Object>} Transparent pass-through generator
 */
export async function* traceAnthropicStream(generator, anthropicRequest, traceContext = {}) {
    const lf = getLangfuseConfig();
    if (!lf.enabled) {
        yield* generator;
        return;
    }

    const startTimeMs = Date.now();
    let firstTokenTimeMs = null;
    let messageId = null;
    let stopReason = 'end_turn';
    const blocksByIndex = new Map();
    const partialJsonByIndex = new Map();
    const usage = {
        input_tokens: 0,
        output_tokens: 0,
        cache_read_input_tokens: 0,
        cache_creation_input_tokens: 0
    };
    let streamError = null;

    try {
        for await (const event of generator) {
            if (!firstTokenTimeMs) {
                firstTokenTimeMs = Date.now();
            }

            if (event?.type === 'message_start' && event.message) {
                messageId = event.message.id || messageId;
                if (event.message.usage) {
                    usage.input_tokens = event.message.usage.input_tokens ?? usage.input_tokens;
                    usage.output_tokens = event.message.usage.output_tokens ?? usage.output_tokens;
                    usage.cache_read_input_tokens = event.message.usage.cache_read_input_tokens ?? usage.cache_read_input_tokens;
                }
            } else if (event?.type === 'content_block_start' && event.content_block) {
                blocksByIndex.set(event.index, { ...event.content_block });
                if (event.content_block.type === 'tool_use' || event.content_block.type === 'server_tool_use') {
                    partialJsonByIndex.set(event.index, '');
                }
            } else if (event?.type === 'content_block_delta' && event.delta) {
                const block = blocksByIndex.get(event.index);
                if (block) {
                    if (event.delta.type === 'thinking_delta' && event.delta.thinking) {
                        block.thinking = (block.thinking || '') + event.delta.thinking;
                    } else if (event.delta.type === 'signature_delta' && event.delta.signature) {
                        block.signature = event.delta.signature;
                    } else if (event.delta.type === 'text_delta' && event.delta.text) {
                        block.text = (block.text || '') + event.delta.text;
                    } else if (event.delta.type === 'input_json_delta' && event.delta.partial_json !== undefined) {
                        partialJsonByIndex.set(event.index, (partialJsonByIndex.get(event.index) || '') + event.delta.partial_json);
                    }
                }
            } else if (event?.type === 'content_block_stop') {
                const block = blocksByIndex.get(event.index);
                if (block && partialJsonByIndex.has(event.index)) {
                    const rawJson = partialJsonByIndex.get(event.index);
                    if (rawJson) {
                        try {
                            block.input = JSON.parse(rawJson);
                        } catch {
                            block.input = { _raw: rawJson };
                        }
                    }
                }
            } else if (event?.type === 'message_delta') {
                if (event.delta?.stop_reason) {
                    stopReason = event.delta.stop_reason;
                }
                if (event.usage) {
                    if (event.usage.input_tokens !== undefined) usage.input_tokens = event.usage.input_tokens;
                    if (event.usage.output_tokens !== undefined) usage.output_tokens = event.usage.output_tokens;
                    if (event.usage.cache_read_input_tokens !== undefined) usage.cache_read_input_tokens = event.usage.cache_read_input_tokens;
                }
            }

            yield event;
        }
    } catch (err) {
        streamError = err;
        throw err;
    } finally {
        const sortedIndices = Array.from(blocksByIndex.keys()).sort((a, b) => a - b);
        const content = sortedIndices.map(idx => blocksByIndex.get(idx));

        recordLangfuseGeneration({
            anthropicRequest,
            response: {
                id: messageId,
                model: anthropicRequest.model,
                content,
                stop_reason: stopReason,
                usage
            },
            error: streamError,
            startTimeMs,
            firstTokenTimeMs,
            endTimeMs: Date.now(),
            traceContext
        });
    }
}
