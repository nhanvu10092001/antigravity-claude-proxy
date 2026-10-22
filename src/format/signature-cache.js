/**
 * Signature Cache
 * In-memory cache for Gemini thoughtSignatures
 *
 * Gemini models require thoughtSignature on tool calls, but Claude Code
 * strips non-standard fields. This cache stores signatures by tool_use_id
 * so they can be restored in subsequent requests.
 *
 * Also caches thinking block signatures with model family for cross-model
 * compatibility checking.
 */

import crypto from 'crypto';
import { GEMINI_SIGNATURE_CACHE_TTL_MS, MIN_SIGNATURE_LENGTH } from '../constants.js';

const signatureCache = new Map();
const thinkingSignatureCache = new Map();
const thinkingTextCache = new Map();
const toolTurnThinkingCache = new Map();

/**
 * Compute a stable SHA-256 hash for thinking text lookup
 * @param {string} text - Thinking text content
 * @returns {string} Hex SHA-256 digest
 */
function hashThinkingText(text) {
    return crypto.createHash('sha256').update(String(text || '').trim()).digest('hex');
}

/**
 * Store a signature for a tool_use_id
 * @param {string} toolUseId - The tool use ID
 * @param {string} signature - The thoughtSignature to cache
 */
export function cacheSignature(toolUseId, signature) {
    if (!toolUseId || !signature) return;
    signatureCache.set(toolUseId, {
        signature,
        timestamp: Date.now()
    });
}

/**
 * Get a cached signature for a tool_use_id
 * @param {string} toolUseId - The tool use ID
 * @returns {string|null} The cached signature or null if not found/expired
 */
export function getCachedSignature(toolUseId) {
    if (!toolUseId) return null;
    const entry = signatureCache.get(toolUseId);
    if (!entry) return null;

    // Check TTL
    if (Date.now() - entry.timestamp > GEMINI_SIGNATURE_CACHE_TTL_MS) {
        signatureCache.delete(toolUseId);
        return null;
    }

    return entry.signature;
}

/**
 * Cache a thinking block signature with its model family
 * @param {string} signature - The thinking signature to cache
 * @param {string} modelFamily - The model family ('claude' or 'gemini')
 */
export function cacheThinkingSignature(signature, modelFamily) {
    if (!signature || signature.length < MIN_SIGNATURE_LENGTH) return;
    thinkingSignatureCache.set(signature, {
        modelFamily,
        timestamp: Date.now()
    });
}

/**
 * Get the cached model family for a thinking signature
 * @param {string} signature - The signature to look up
 * @returns {string|null} 'claude', 'gemini', or null if not found/expired
 */
export function getCachedSignatureFamily(signature) {
    if (!signature) return null;
    const entry = thinkingSignatureCache.get(signature);
    if (!entry) return null;

    // Check TTL
    if (Date.now() - entry.timestamp > GEMINI_SIGNATURE_CACHE_TTL_MS) {
        thinkingSignatureCache.delete(signature);
        return null;
    }

    return entry.modelFamily;
}

/**
 * Cache a thinking signature by its thinking text content (for OpenAI clients that strip signature)
 * @param {string} thinkingText - The thinking text
 * @param {string} signature - The thinking signature
 * @param {string} modelFamily - The model family ('claude' or 'gemini')
 */
export function cacheThinkingByText(thinkingText, signature, modelFamily) {
    if (!thinkingText || !signature || signature.length < MIN_SIGNATURE_LENGTH) return;
    const key = hashThinkingText(thinkingText);
    thinkingTextCache.set(key, {
        thinking: thinkingText,
        signature,
        modelFamily,
        timestamp: Date.now()
    });
}

/**
 * Get a cached thinking signature by thinking text content
 * @param {string} thinkingText - The thinking text to look up
 * @returns {{thinking: string, signature: string, modelFamily: string}|null}
 */
export function getCachedSignatureByThinkingText(thinkingText) {
    if (!thinkingText) return null;
    const key = hashThinkingText(thinkingText);
    const entry = thinkingTextCache.get(key);
    if (!entry) return null;

    if (Date.now() - entry.timestamp > GEMINI_SIGNATURE_CACHE_TTL_MS) {
        thinkingTextCache.delete(key);
        return null;
    }

    return entry;
}

/**
 * Cache signed thinking blocks associated with a tool_use_id emitted in the same assistant turn.
 * Allows OpenAI clients that strip reasoning_content on tool call turns to still restore thinking blocks.
 * @param {string} toolUseId - The tool use / tool call ID
 * @param {Array<{thinking: string, signature: string, modelFamily?: string}>} thinkingBlocks - Signed thinking blocks
 */
export function cacheTurnThinkingByToolId(toolUseId, thinkingBlocks) {
    if (!toolUseId || !Array.isArray(thinkingBlocks) || thinkingBlocks.length === 0) return;
    const validBlocks = thinkingBlocks.filter(
        b => b && b.thinking && b.signature && b.signature.length >= MIN_SIGNATURE_LENGTH
    );
    if (validBlocks.length === 0) return;
    toolTurnThinkingCache.set(toolUseId, {
        thinkingBlocks: validBlocks.map(b => ({ ...b })),
        timestamp: Date.now()
    });
}

/**
 * Get cached signed thinking blocks associated with a tool_use_id
 * @param {string} toolUseId - The tool use / tool call ID
 * @returns {Array<{thinking: string, signature: string, modelFamily?: string}>|null}
 */
export function getCachedTurnThinkingByToolId(toolUseId) {
    if (!toolUseId) return null;
    const entry = toolTurnThinkingCache.get(toolUseId);
    if (!entry) return null;

    if (Date.now() - entry.timestamp > GEMINI_SIGNATURE_CACHE_TTL_MS) {
        toolTurnThinkingCache.delete(toolUseId);
        return null;
    }

    return entry.thinkingBlocks;
}

/**
 * Clear all entries from the thinking signature cache.
 * Used for testing cold cache scenarios.
 */
export function clearThinkingSignatureCache() {
    thinkingSignatureCache.clear();
    thinkingTextCache.clear();
    toolTurnThinkingCache.clear();
}
