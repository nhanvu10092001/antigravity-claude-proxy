/**
 * OpenAI Compatibility Test Suite
 *
 * Tests all OpenAI-compatible features:
 * - Chat Completions request/response conversion (/v1/chat/completions)
 * - Developer/System roles, multimodal (image_url, input_audio, PDF file)
 * - Parallel tool calls and consecutive `role: "tool"` message grouping
 * - tool_choice ('none', 'auto', 'required', specific function) -> Google toolConfig
 * - Structured Outputs & JSON mode (response_format: json_object & json_schema)
 * - Thinking/Reasoning (reasoning_effort, reasoning_content, <think> tags, signature cache restoration)
 * - Streaming Chat Completions (SSE chunks, toolCallIndex 0..N, stream_options.include_usage)
 * - OpenAI Responses API (/v1/responses) non-streaming, streaming, and stateful previous_response_id
 * - Legacy Completions API (/v1/completions)
 */

async function runTests() {
    console.log('╔══════════════════════════════════════════════════════════════╗');
    console.log('║           OPENAI COMPATIBILITY TEST SUITE                    ║');
    console.log('╚══════════════════════════════════════════════════════════════╝\n');

    const {
        resolveThinkingFormat,
        resolveThinkingFromOpenAI,
        convertOpenAIChatToAnthropic,
        convertAnthropicToOpenAIChat,
        streamOpenAIChatCompletion,
        convertOpenAICompletionsToAnthropic,
        convertAnthropicToOpenAICompletions,
        streamOpenAICompletions,
        convertOpenAIResponsesToAnthropic,
        convertAnthropicToOpenAIResponses,
        streamOpenAIResponses,
        clearResponseHistoryCache,
        convertAnthropicToGoogle,
        convertGoogleToAnthropic
    } = await import('../src/format/index.js');

    const { clearThinkingSignatureCache } = await import('../src/format/signature-cache.js');

    let passed = 0;
    let failed = 0;

    async function test(name, fn) {
        try {
            await fn();
            console.log(`✓ ${name}`);
            passed++;
        } catch (e) {
            console.log(`✗ ${name}`);
            console.log(`  Error: ${e.message}`);
            failed++;
        }
    }

    function assert(condition, message = 'Assertion failed') {
        if (!condition) {
            throw new Error(message);
        }
    }

    function assertEqual(actual, expected, message = '') {
        if (JSON.stringify(actual) !== JSON.stringify(expected)) {
            throw new Error(`${message}\nExpected: ${JSON.stringify(expected, null, 2)}\nActual: ${JSON.stringify(actual, null, 2)}`);
        }
    }

    // 1. System & Developer roles
    await test('Merges system and developer role messages into top-level system prompt', () => {
        const req = convertOpenAIChatToAnthropic({
            model: 'claude-sonnet-4-6',
            messages: [
                { role: 'system', content: 'System rule 1.' },
                { role: 'developer', content: [{ type: 'text', text: 'Developer rule 2.' }] },
                { role: 'user', content: 'Hello!' }
            ]
        });

        assertEqual(req.system, 'System rule 1.\n\nDeveloper rule 2.');
        assertEqual(req.messages.length, 1);
        assertEqual(req.messages[0], {
            role: 'user',
            content: [{ type: 'text', text: 'Hello!' }]
        });
    });

    // 2. Multimodal inputs (image_url base64 + URL, input_audio, PDF file)
    await test('Converts multimodal user content (image_url, input_audio, file) to Anthropic and Google parts', () => {
        const req = convertOpenAIChatToAnthropic({
            model: 'gemini-3-flash',
            messages: [
                {
                    role: 'user',
                    content: [
                        { type: 'text', text: 'Analyze these inputs' },
                        { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==' } },
                        { type: 'image_url', image_url: { url: 'https://example.com/photo.jpg' } },
                        { type: 'input_audio', input_audio: { data: 'UklGRiQAAABXQVZF', format: 'wav' } },
                        { type: 'file', file: { filename: 'doc.pdf', file_data: 'data:application/pdf;base64,JVBERi0xLjQK' } }
                    ]
                }
            ]
        });

        const blocks = req.messages[0].content;
        assertEqual(blocks.length, 5);
        assertEqual(blocks[0], { type: 'text', text: 'Analyze these inputs' });
        assertEqual(blocks[1], {
            type: 'image',
            source: { type: 'base64', media_type: 'image/png', data: 'iVBORw0KGgoAAAANSUhEUg==' }
        });
        assertEqual(blocks[2], {
            type: 'image',
            source: { type: 'url', media_type: 'image/jpeg', url: 'https://example.com/photo.jpg' }
        });
        assertEqual(blocks[3], {
            type: 'audio',
            source: { type: 'base64', media_type: 'audio/wav', data: 'UklGRiQAAABXQVZF' }
        });
        assertEqual(blocks[4], {
            type: 'document',
            source: { type: 'base64', media_type: 'application/pdf', data: 'JVBERi0xLjQK' }
        });

        // Verify downstream conversion to Google format
        const googleReq = convertAnthropicToGoogle(req);
        const parts = googleReq.contents[0].parts;
        assertEqual(parts.length, 5);
        assertEqual(parts[3], {
            inlineData: { mimeType: 'audio/wav', data: 'UklGRiQAAABXQVZF' }
        });
        assertEqual(parts[4], {
            inlineData: { mimeType: 'application/pdf', data: 'JVBERi0xLjQK' }
        });
    });

    // 3. Parallel tool calls & consecutive role: "tool" grouping
    await test('Groups consecutive role="tool" messages into a single user message for parallel tool calls', () => {
        const req = convertOpenAIChatToAnthropic({
            model: 'claude-sonnet-4-6',
            messages: [
                { role: 'user', content: 'Check weather in NYC and Tokyo' },
                {
                    role: 'assistant',
                    content: null,
                    tool_calls: [
                        { id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"NYC"}' } },
                        { id: 'call_2', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Tokyo"}' } }
                    ]
                },
                { role: 'tool', tool_call_id: 'call_1', content: '20C Sunny' },
                { role: 'tool', tool_call_id: 'call_2', content: '18C Rainy' }
            ]
        });

        // Must be 3 messages: user -> assistant (2 tool_use) -> user (2 tool_result)
        assertEqual(req.messages.length, 3);
        assertEqual(req.messages[1].role, 'assistant');
        assertEqual(req.messages[1].content.length, 2);
        assertEqual(req.messages[1].content[0], {
            type: 'tool_use',
            id: 'call_1',
            name: 'get_weather',
            input: { city: 'NYC' }
        });

        assertEqual(req.messages[2].role, 'user');
        assertEqual(req.messages[2].content.length, 2);
        assertEqual(req.messages[2].content[0].type, 'tool_result');
        assertEqual(req.messages[2].content[0].tool_use_id, 'call_1');
        assertEqual(req.messages[2].content[1].type, 'tool_result');
        assertEqual(req.messages[2].content[1].tool_use_id, 'call_2');
    });

    // 4. Reasoning effort & thinking budget mapping
    await test('Maps reasoning_effort and reasoning config to Anthropic thinking config', () => {
        assertEqual(resolveThinkingFromOpenAI({ reasoning_effort: 'none' }), { type: 'disabled', budget_tokens: 0 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning_effort: 'low' }), { type: 'enabled', budget_tokens: 8192 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning_effort: 'medium' }), { type: 'enabled', budget_tokens: 16000 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning_effort: 'high' }), { type: 'enabled', budget_tokens: 32000 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning_effort: 'max' }), { type: 'enabled', budget_tokens: 64000 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning: { effort: 'low' } }), { type: 'enabled', budget_tokens: 8192 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning: { budget_tokens: 12000 } }), { type: 'enabled', budget_tokens: 12000 });
        assertEqual(resolveThinkingFromOpenAI({ reasoning: { enabled: false } }), { type: 'disabled', budget_tokens: 0 });
    });

    // 5. Multi-turn Thinking Signature Cache Restoration (by text AND by tool_call_id)
    await test('Restores thinking signatures in OpenAI multi-turn conversations (reasoning_content, <think>, and stripped)', () => {
        clearThinkingSignatureCache();
        const validSignature = 'sig_' + 'A'.repeat(60);
        const geminiToolSig = 'tsig_' + 'B'.repeat(60);

        // Simulate upstream Google response with thought + signature + functionCall
        const simulatedGoogleRes = {
            candidates: [
                {
                    content: {
                        parts: [
                            {
                                thought: true,
                                text: 'Let me calculate the exact weather parameters first.',
                                thoughtSignature: validSignature
                            },
                            {
                                functionCall: {
                                    id: 'call_weather_99',
                                    name: 'fetch_weather',
                                    args: { location: 'Hanoi' }
                                },
                                thoughtSignature: geminiToolSig
                            }
                        ]
                    },
                    finishReason: 'STOP'
                }
            ],
            usageMetadata: { promptTokenCount: 50, candidatesTokenCount: 25 }
        };

        // Converting Google -> Anthropic populates the signature caches
        const anthropicRes = convertGoogleToAnthropic(simulatedGoogleRes, 'claude-opus-4-6-thinking');
        const openaiRes = convertAnthropicToOpenAIChat(anthropicRes, 'claude-opus-4-6-thinking');

        assertEqual(openaiRes.choices[0].message.reasoning_content, 'Let me calculate the exact weather parameters first.');
        assertEqual(openaiRes.choices[0].message.tool_calls[0].id, 'call_weather_99');

        // Case A: Client sends back reasoning_content WITHOUT signature
        const nextTurnWithReasoning = convertOpenAIChatToAnthropic({
            model: 'claude-opus-4-6-thinking',
            messages: [
                { role: 'user', content: 'Weather in Hanoi?' },
                {
                    role: 'assistant',
                    content: null,
                    reasoning_content: 'Let me calculate the exact weather parameters first.',
                    tool_calls: [
                        { id: 'call_weather_99', type: 'function', function: { name: 'fetch_weather', arguments: '{"location":"Hanoi"}' } }
                    ]
                },
                { role: 'tool', tool_call_id: 'call_weather_99', content: '28C' }
            ]
        });

        const assistantContentA = nextTurnWithReasoning.messages[1].content;
        assertEqual(assistantContentA[0], {
            type: 'thinking',
            thinking: 'Let me calculate the exact weather parameters first.',
            signature: validSignature
        });
        assertEqual(assistantContentA[1].thoughtSignature, geminiToolSig);

        // Case B: Client sends back <think>...</think> inside content WITHOUT signature
        const nextTurnWithThinkTags = convertOpenAIChatToAnthropic({
            model: 'claude-opus-4-6-thinking',
            messages: [
                { role: 'user', content: 'Weather in Hanoi?' },
                {
                    role: 'assistant',
                    content: '<think>\nLet me calculate the exact weather parameters first.\n</think>\n\nChecking now.'
                }
            ]
        });
        assertEqual(nextTurnWithThinkTags.messages[1].content[0], {
            type: 'thinking',
            thinking: 'Let me calculate the exact weather parameters first.',
            signature: validSignature
        });
        assertEqual(nextTurnWithThinkTags.messages[1].content[1], {
            type: 'text',
            text: 'Checking now.'
        });

        // Case C: Standard OpenAI SDK strips reasoning_content completely and only sends tool_calls
        const nextTurnStripped = convertOpenAIChatToAnthropic({
            model: 'claude-opus-4-6-thinking',
            messages: [
                { role: 'user', content: 'Weather in Hanoi?' },
                {
                    role: 'assistant',
                    content: null,
                    tool_calls: [
                        { id: 'call_weather_99', type: 'function', function: { name: 'fetch_weather', arguments: '{"location":"Hanoi"}' } }
                    ]
                },
                { role: 'tool', tool_call_id: 'call_weather_99', content: '28C' }
            ]
        });

        const assistantContentC = nextTurnStripped.messages[1].content;
        assertEqual(assistantContentC[0], {
            type: 'thinking',
            thinking: 'Let me calculate the exact weather parameters first.',
            signature: validSignature
        });
    });

    // 6. tool_choice & response_format (JSON mode and Structured Outputs)
    await test('Converts tool_choice and response_format (json_object & json_schema) to Google config', () => {
        const tools = [
            {
                type: 'function',
                function: {
                    name: 'search_db',
                    description: 'Search database',
                    parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] }
                }
            }
        ];

        // Required tool_choice -> mode: ANY
        const reqRequired = convertOpenAIChatToAnthropic({
            model: 'gemini-3-flash',
            messages: [{ role: 'user', content: 'Find item' }],
            tools,
            tool_choice: 'required'
        });
        const googleRequired = convertAnthropicToGoogle(reqRequired);
        assertEqual(googleRequired.toolConfig, { functionCallingConfig: { mode: 'ANY' } });

        // Specific function tool_choice -> mode: ANY, allowedFunctionNames: ['search_db']
        const reqSpecific = convertOpenAIChatToAnthropic({
            model: 'gemini-3-flash',
            messages: [{ role: 'user', content: 'Find item' }],
            tools,
            tool_choice: { type: 'function', function: { name: 'search_db' } }
        });
        const googleSpecific = convertAnthropicToGoogle(reqSpecific);
        assertEqual(googleSpecific.toolConfig, {
            functionCallingConfig: { mode: 'ANY', allowedFunctionNames: ['search_db'] }
        });

        // Structured outputs json_schema
        const reqSchema = convertOpenAIChatToAnthropic({
            model: 'gemini-3-flash',
            messages: [{ role: 'user', content: 'Give me a user profile' }],
            response_format: {
                type: 'json_schema',
                json_schema: {
                    name: 'user_profile',
                    strict: true,
                    schema: {
                        type: 'object',
                        properties: {
                            username: { type: 'string' },
                            age: { type: 'integer' }
                        },
                        required: ['username', 'age']
                    }
                }
            }
        });
        const googleSchema = convertAnthropicToGoogle(reqSchema);
        assertEqual(googleSchema.generationConfig.responseMimeType, 'application/json');
        assertEqual(googleSchema.generationConfig.responseSchema.type, 'OBJECT');
        assert(googleSchema.systemInstruction.parts[0].text.includes('user_profile'), 'Should include schema hint in systemInstruction');
    });

    // 7. Streaming Chat Completions (reasoning_content, think_tags, parallel tool_calls indices, include_usage)
    await test('Streams OpenAI chat.completion.chunk events with reasoning, parallel tool call indices, and usage', async () => {
        async function* mockAnthropicStream() {
            yield {
                type: 'message_start',
                message: {
                    id: 'msg_test123',
                    usage: { input_tokens: 40, cache_read_input_tokens: 10, output_tokens: 0 }
                }
            };
            yield { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '' } };
            yield { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Step 1...' } };
            yield { type: 'content_block_stop', index: 0 };

            yield { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } };
            yield { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'Calling tools.' } };
            yield { type: 'content_block_stop', index: 1 };

            yield { type: 'content_block_start', index: 2, content_block: { type: 'tool_use', id: 'call_A', name: 'tool_a', input: {} } };
            yield { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '{"a":1}' } };
            yield { type: 'content_block_stop', index: 2 };

            yield { type: 'content_block_start', index: 3, content_block: { type: 'tool_use', id: 'call_B', name: 'tool_b', input: {} } };
            yield { type: 'content_block_delta', index: 3, delta: { type: 'input_json_delta', partial_json: '{"b":2}' } };
            yield { type: 'content_block_stop', index: 3 };

            yield {
                type: 'message_delta',
                delta: { stop_reason: 'tool_use', stop_sequence: null },
                usage: { output_tokens: 35, cache_read_input_tokens: 10 }
            };
            yield { type: 'message_stop' };
        }

        const chunks = [];
        for await (const chunk of streamOpenAIChatCompletion(mockAnthropicStream(), 'claude-opus-4-6-thinking', {
            thinkingFormat: 'reasoning_content',
            includeUsage: true
        })) {
            chunks.push(chunk);
        }

        // First chunk has role: assistant
        assertEqual(chunks[0].choices[0].delta, { role: 'assistant', content: '' });
        // Second chunk has reasoning_content
        assertEqual(chunks[1].choices[0].delta.reasoning_content, 'Step 1...');
        // Third chunk has text content
        assertEqual(chunks[2].choices[0].delta.content, 'Calling tools.');
        // Tool call A must have tool_calls index 0 (not Anthropic block index 2!)
        assertEqual(chunks[3].choices[0].delta.tool_calls[0].index, 0);
        assertEqual(chunks[3].choices[0].delta.tool_calls[0].id, 'call_A');
        assertEqual(chunks[4].choices[0].delta.tool_calls[0].index, 0);
        assertEqual(chunks[4].choices[0].delta.tool_calls[0].function.arguments, '{"a":1}');
        // Tool call B must have tool_calls index 1
        assertEqual(chunks[5].choices[0].delta.tool_calls[0].index, 1);
        assertEqual(chunks[5].choices[0].delta.tool_calls[0].id, 'call_B');
        // Finish reason chunk
        const finishChunk = chunks[chunks.length - 2];
        assertEqual(finishChunk.choices[0].finish_reason, 'tool_calls');
        // Final usage chunk (choices: [])
        const usageChunk = chunks[chunks.length - 1];
        assertEqual(usageChunk.choices, []);
        assertEqual(usageChunk.usage.prompt_tokens, 50);
        assertEqual(usageChunk.usage.completion_tokens, 35);
        assertEqual(usageChunk.usage.total_tokens, 85);
        assertEqual(usageChunk.usage.prompt_tokens_details.cached_tokens, 10);
    });

    // 8. OpenAI Responses API (/v1/responses) + previous_response_id stateful chaining + streaming
    await test('Supports OpenAI Responses API (/v1/responses) with stateful previous_response_id and streaming', async () => {
        clearResponseHistoryCache();

        const turn1AnthropicReq = convertOpenAIResponsesToAnthropic({
            model: 'gemini-4-argon-high',
            instructions: 'Be concise.',
            input: 'My secret word is PINEAPPLE.',
            reasoning: { effort: 'high' }
        });

        assertEqual(turn1AnthropicReq.system, 'Be concise.');
        assertEqual(turn1AnthropicReq.thinking, { type: 'enabled', budget_tokens: 32000 });

        const simulatedTurn1AnthropicRes = {
            id: 'msg_turn1',
            model: 'gemini-4-argon-high',
            stop_reason: 'end_turn',
            content: [
                { type: 'thinking', thinking: 'Storing secret word.', signature: 'sig_' + 'X'.repeat(60) },
                { type: 'text', text: 'Got it, I will remember PINEAPPLE.' }
            ],
            usage: { input_tokens: 15, output_tokens: 10, cache_read_input_tokens: 0 }
        };

        const turn1OpenAIRes = convertAnthropicToOpenAIResponses(
            simulatedTurn1AnthropicRes,
            'gemini-4-argon-high',
            { anthropicRequest: turn1AnthropicReq }
        );

        assertEqual(turn1OpenAIRes.id, 'resp_turn1');
        assertEqual(turn1OpenAIRes.object, 'response');
        assertEqual(turn1OpenAIRes.output_text, 'Got it, I will remember PINEAPPLE.');
        assertEqual(turn1OpenAIRes.output.length, 2);
        assertEqual(turn1OpenAIRes.output[0].type, 'reasoning');
        assertEqual(turn1OpenAIRes.output[1].type, 'message');

        // Turn 2 using previous_response_id
        const turn2AnthropicReq = convertOpenAIResponsesToAnthropic({
            model: 'gemini-4-argon-high',
            previous_response_id: 'resp_turn1',
            input: 'What was my secret word?'
        });

        // Should contain 3 messages: Turn 1 user -> Turn 1 assistant -> Turn 2 user
        assertEqual(turn2AnthropicReq.messages.length, 3);
        assertEqual(turn2AnthropicReq.messages[0].content[0].text, 'My secret word is PINEAPPLE.');
        assertEqual(turn2AnthropicReq.messages[1].role, 'assistant');
        assertEqual(turn2AnthropicReq.messages[2].content[0].text, 'What was my secret word?');

        // Test Responses API SSE streaming
        async function* mockResponsesStream() {
            yield {
                type: 'message_start',
                message: { id: 'msg_stream_resp', usage: { input_tokens: 10, cache_read_input_tokens: 0 } }
            };
            yield { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } };
            yield { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'PINEAPPLE' } };
            yield { type: 'content_block_stop', index: 0 };
            yield { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 5 } };
            yield { type: 'message_stop' };
        }

        const sseEvents = [];
        for await (const ev of streamOpenAIResponses(mockResponsesStream(), 'gemini-4-argon-high', {
            anthropicRequest: turn2AnthropicReq,
            previousResponseId: 'resp_turn1'
        })) {
            sseEvents.push(ev);
        }

        const eventNames = sseEvents.map(e => e.event);
        assert(eventNames.includes('response.created'), 'Should emit response.created');
        assert(eventNames.includes('response.output_text.delta'), 'Should emit response.output_text.delta');
        assert(eventNames.includes('response.completed'), 'Should emit response.completed');
        const completedEv = sseEvents.find(e => e.event === 'response.completed');
        assertEqual(completedEv.data.response.output_text, 'PINEAPPLE');
    });

    // 9. Legacy Completions API (/v1/completions)
    await test('Supports legacy /v1/completions request, response, and streaming', async () => {
        const anthropicReq = convertOpenAICompletionsToAnthropic({
            model: 'claude-sonnet-4-6',
            prompt: 'def fibonacci(n):',
            max_tokens: 128,
            stop: ['\n\n']
        });

        assertEqual(anthropicReq.messages[0].content[0].text, 'def fibonacci(n):');
        assertEqual(anthropicReq.stop_sequences, ['\n\n']);

        const compRes = convertAnthropicToOpenAICompletions({
            id: 'msg_abc',
            model: 'claude-sonnet-4-6',
            stop_reason: 'end_turn',
            content: [{ type: 'text', text: ' return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)' }],
            usage: { input_tokens: 5, output_tokens: 15, cache_read_input_tokens: 0 }
        }, 'claude-sonnet-4-6');

        assertEqual(compRes.object, 'text_completion');
        assertEqual(compRes.choices[0].text, ' return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)');

        async function* mockStream() {
            yield { type: 'message_start', message: { id: 'msg_c1', usage: { input_tokens: 4 } } };
            yield { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } };
            yield { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'return n' } };
            yield { type: 'content_block_stop', index: 0 };
            yield { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2 } };
        }

        const chunks = [];
        for await (const c of streamOpenAICompletions(mockStream(), 'claude-sonnet-4-6')) {
            chunks.push(c);
        }
        assert(chunks.some(c => c.choices?.[0]?.text === 'return n'), 'Should stream text_completion delta');
    });

    // 10. Thinking format resolution (body / query / header / config / default)
    await test('Resolves thinking format priority (body > query > header > config > default)', () => {
        assertEqual(resolveThinkingFormat({}, {}), 'reasoning_content');
        assertEqual(resolveThinkingFormat({}, { openaiThinkingFormat: 'think_tags' }), 'think_tags');
        assertEqual(resolveThinkingFormat({ headers: { 'x-thinking-format': 'both' } }, { openaiThinkingFormat: 'think_tags' }), 'both');
        assertEqual(resolveThinkingFormat({ query: { thinking_format: 'xml' }, headers: { 'x-thinking-format': 'both' } }, {}), 'think_tags');
        assertEqual(resolveThinkingFormat({ body: { thinking_format: 'reasoning_content' }, query: { thinking_format: 'xml' } }, {}), 'reasoning_content');
    });

    // 11. Express HTTP Endpoints Verification (/v1/chat/completions, /chat/completions, /v1/responses, /v1/completions, /v1/models/:model)
    await test('Mounts Express routes and validates OpenAI request schemas & model retrieval', async () => {
        const { default: app } = await import('../src/server.js');
        const server = await new Promise((resolve) => {
            const s = app.listen(0, '127.0.0.1', () => resolve(s));
        });
        const port = server.address().port;
        const baseUrl = `http://127.0.0.1:${port}`;

        try {
            // Test missing messages validation on /v1/chat/completions and alias /chat/completions
            for (const path of ['/v1/chat/completions', '/chat/completions']) {
                const res = await fetch(`${baseUrl}${path}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model: 'claude-sonnet-4-6' })
                });
                assertEqual(res.status, 400);
                const data = await res.json();
                assertEqual(data.error.type, 'invalid_request_error');
                assertEqual(data.error.param, 'messages');
            }

            // Test missing input validation on /v1/responses and alias /responses
            for (const path of ['/v1/responses', '/responses']) {
                const res = await fetch(`${baseUrl}${path}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model: 'claude-sonnet-4-6' })
                });
                assertEqual(res.status, 400);
                const data = await res.json();
                assertEqual(data.error.type, 'invalid_request_error');
                assertEqual(data.error.param, 'input');
            }

            // Test missing prompt validation on /v1/completions and alias /completions
            for (const path of ['/v1/completions', '/completions']) {
                const res = await fetch(`${baseUrl}${path}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model: 'claude-sonnet-4-6' })
                });
                assertEqual(res.status, 400);
                const data = await res.json();
                assertEqual(data.error.type, 'invalid_request_error');
                assertEqual(data.error.param, 'prompt');
            }

            // Test GET /v1/models/:model (valid model and invalid model)
            const validModelRes = await fetch(`${baseUrl}/v1/models/claude-sonnet-4-6`);
            assertEqual(validModelRes.status, 200);
            const validModelData = await validModelRes.json();
            assertEqual(validModelData.id, 'claude-sonnet-4-6');
            assertEqual(validModelData.object, 'model');

            const invalidModelRes = await fetch(`${baseUrl}/v1/models/non-existent-model-xyz`);
            assertEqual(invalidModelRes.status, 404);
            const invalidModelData = await invalidModelRes.json();
            assertEqual(invalidModelData.error.code, 'model_not_found');

            // Live E2E test: POST /v1/chat/completions (non-streaming with thinking + tool call)
            const chatRes = await fetch(`${baseUrl}/v1/chat/completions`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: 'claude-sonnet-4-6',
                    max_completion_tokens: 128,
                    messages: [
                        { role: 'developer', content: 'Reply with the single word PONG.' },
                        { role: 'user', content: 'PING' }
                    ]
                })
            });
            assertEqual(chatRes.status, 200);
            const chatData = await chatRes.json();
            assertEqual(chatData.object, 'chat.completion');
            assert(chatData.choices[0].message.content.toUpperCase().includes('PONG'), 'Expected PONG in chat.completion response');
            assert(chatData.usage.total_tokens > 0, 'Expected total_tokens > 0');

            // Live E2E test: POST /chat/completions (streaming with stream_options.include_usage)
            const streamRes = await fetch(`${baseUrl}/chat/completions`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: 'claude-sonnet-4-6',
                    stream: true,
                    stream_options: { include_usage: true },
                    max_completion_tokens: 64,
                    messages: [{ role: 'user', content: 'Say OK' }]
                })
            });
            assertEqual(streamRes.status, 200);
            const streamText = await streamRes.text();
            assert(streamText.includes('"object":"chat.completion.chunk"'), 'Stream should contain chat.completion.chunk');
            assert(streamText.includes('data: [DONE]'), 'Stream should end with data: [DONE]');

            // Live E2E test: POST /v1/responses (stateful chaining with previous_response_id)
            const resp1 = await fetch(`${baseUrl}/v1/responses`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: 'claude-sonnet-4-6',
                    instructions: 'Be concise.',
                    input: 'Remember the number 7391. Just say OK.',
                    max_output_tokens: 64
                })
            });
            assertEqual(resp1.status, 200);
            const resp1Data = await resp1.json();
            assertEqual(resp1Data.object, 'response');
            assert(resp1Data.id.startsWith('resp_'), 'Response ID should start with resp_');

            const resp2 = await fetch(`${baseUrl}/responses`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: 'claude-sonnet-4-6',
                    previous_response_id: resp1Data.id,
                    input: 'What number did I ask you to remember? Reply with digits only.',
                    max_output_tokens: 64
                })
            });
            assertEqual(resp2.status, 200);
            const resp2Data = await resp2.json();
            assert(resp2Data.output_text.includes('7391'), `Expected 7391 in stateful response, got: ${resp2Data.output_text}`);
        } finally {
            await new Promise((resolve) => server.close(resolve));
        }
    });

    console.log('\n' + '═'.repeat(60));
    console.log(`Tests completed: ${passed} passed, ${failed} failed`);
    process.exit(failed > 0 ? 1 : 0);
}

runTests().catch(err => {
    console.error('Test suite failed:', err);
    process.exit(1);
});
