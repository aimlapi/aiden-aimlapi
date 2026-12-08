/**
 * AI/ML API — provider row, setup wizard entry, key validation, live model
 * discovery, readiness probe, opt-in web-search backend and MCP catalog entry.
 *
 * The security-relevant assertions: the AI/ML API key is only ever sent to
 * the exact hosts api.aimlapi.com / tools.aimlapi.com, never follows a
 * redirect, and nothing changes for users who did not opt in.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { promises as fs } from 'node:fs';
import path from 'node:path';
import os from 'node:os';

import { PROVIDER_REGISTRY } from '../../../providers/v4/registry';
import { MODEL_CATALOG } from '../../../providers/v4/modelCatalog';
import { PROVIDER_MODEL_POLICIES } from '../../../providers/v4/providerPolicies';
import { PROVIDERS } from '../../../cli/v4/setupWizard';
import { validateProviderKey } from '../../../cli/v4/keyValidator';
import { runProbe } from '../../../core/v4/providers/probe';
import { fetchModels, clearModelDiscoveryCache } from '../../../core/v4/providers/modelFetch';
import { KNOWN_PROVIDER_KEYS } from '../../../cli/v4/envSources';
import { RuntimeResolver } from '../../../providers/v4/runtimeResolver';
import { CredentialResolver } from '../../../providers/v4/credentialResolver';
import {
  AIMLAPI_TOOLS_RUN_URL,
  isAimlapiSearchEnabled,
  searchViaAimlapi,
} from '../../../core/webSearch';
import {
  MCP_CATALOG,
  findCatalogEntry,
  isConnectable,
  catalogEntryToRawConfig,
} from '../../../cli/v4/commands/mcpCatalog';

const FAKE_KEY = 'aiml-test-key-not-real';

function hostOf(u: unknown): string {
  return new URL(String(u)).host;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

describe('AI/ML API provider registry row', () => {
  it('is a paid chat_completions provider pinned to api.aimlapi.com', () => {
    const e = PROVIDER_REGISTRY.aimlapi;
    expect(e).toBeDefined();
    expect(e.displayName).toBe('AI/ML API');
    expect(e.apiMode).toBe('chat_completions');
    expect(e.baseUrl).toBe('https://api.aimlapi.com/v1');
    expect(e.apiKeyEnvVar).toBe('AIMLAPI_API_KEY');
    expect(e.tier).toBe('paid');
    expect(e.billingTier).toBe('paid');
    // Never an auto-escalation target without explicit per-user consent.
    expect(e.paidFallbackConsent).toBeUndefined();
    expect(e.extraHeaders).toBeUndefined();
    expect(e.supportsToolCalling).toBe(true);
  });

  it('default model is a tool + vision capable catalog entry', () => {
    const policy = PROVIDER_MODEL_POLICIES.aimlapi;
    expect(policy.mainDefault).toBe('openai/gpt-5.4-mini');
    const rows = MODEL_CATALOG.filter((m) => m.providerId === 'aimlapi');
    expect(rows.map((m) => m.id).sort()).toEqual([...policy.curatedModels].sort());
    const def = rows.filter((m) => m.isDefault);
    expect(def.map((m) => m.id)).toEqual(['openai/gpt-5.4-mini']);
    expect(def[0].supportsToolCalling).toBe(true);
    expect(def[0].supportsVision).toBe(true);
  });

  it('AIMLAPI_API_KEY is part of the known provider-key surface', () => {
    expect(KNOWN_PROVIDER_KEYS).toContain('AIMLAPI_API_KEY');
  });
});

describe('AI/ML API in the setup wizard', () => {
  it('is listed in the paid block after Together; Groq stays the first-run default', () => {
    const ids = PROVIDERS.map((p) => p.id);
    const idx = ids.indexOf('aimlapi');
    expect(idx).toBeGreaterThan(ids.indexOf('together'));
    expect(idx).toBeLessThan(ids.indexOf('chatgpt-plus'));
    expect(ids[0]).toBe('groq');
    const p = PROVIDERS[idx];
    expect(p.kind).toBe('key');
    expect(p.envVar).toBe('AIMLAPI_API_KEY');
    expect(p.defaultModel).toBe('openai/gpt-5.4-mini');
    expect(p.keyUrl).toBe('https://aimlapi.com/app/keys');
  });
});

describe('AI/ML API key validation', () => {
  it('checks the key against the auth-gated /v1/key on api.aimlapi.com', async () => {
    const f = vi.fn(async () => jsonResponse({ ok: true }));
    const r = await validateProviderKey('aimlapi', FAKE_KEY, undefined, f as unknown as typeof fetch);
    expect(r.valid).toBe(true);
    expect(r.skipped).toBeFalsy();
    expect(f).toHaveBeenCalledTimes(1);
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('https://api.aimlapi.com/v1/key');
    expect((init.headers as Record<string, string>).Authorization).toBe(`Bearer ${FAKE_KEY}`);
  });

  it('reports an invalid key on 401', async () => {
    const f = vi.fn(async () => jsonResponse({ error: 'unauthorized' }, 401));
    const r = await validateProviderKey('aimlapi', FAKE_KEY, undefined, f as unknown as typeof fetch);
    expect(r.valid).toBe(false);
  });
});

describe('AI/ML API live model discovery', () => {
  beforeEach(() => clearModelDiscoveryCache());

  it('keeps only tool-capable openai/chat-completions rows, de-duplicated, from api.aimlapi.com', async () => {
    const f = vi.fn(async () => jsonResponse({
      data: [
        { id: 'openai/gpt-5.4-mini', type: 'openai/chat-completions', info: { name: 'GPT-5.4 Mini', contextLength: 400000 }, capabilities: ['tools', 'streaming', 'vision'] },
        { id: 'openai/gpt-5.4-mini', type: 'openai/responses/submit', capabilities: ['tools'] },
        { id: 'openai/gpt-5.4-mini', type: 'openai/chat-completions', capabilities: ['tools'] },
        { id: 'flux/schnell', type: 'image', capabilities: [] },
        { id: 'openai/gpt-5.4-pro', type: 'openai/responses/submit', capabilities: ['tools'] },
        { id: 'some/no-tools-chat', type: 'openai/chat-completions', capabilities: ['streaming'] },
        { id: 'deepseek/deepseek-v4-flash', type: 'openai/chat-completions', info: { contextLength: 1000000 }, capabilities: ['tools'] },
      ],
    }));
    const r = await fetchModels({ providerId: 'aimlapi', apiKey: FAKE_KEY, fetchImpl: f as unknown as typeof fetch, refresh: true });
    expect(r.source).toBe('live');
    expect(r.models.map((m) => m.id).sort()).toEqual(['deepseek/deepseek-v4-flash', 'openai/gpt-5.4-mini']);
    const def = r.models.find((m) => m.id === 'openai/gpt-5.4-mini')!;
    expect(def.recommended).toBe(true);
    expect(def.contextLength).toBe(400000);
    // `include=all` is what carries the per-row `capabilities` used above.
    expect((f.mock.calls as unknown as [string][]).map((c) => String(c[0]))).toEqual([
      'https://api.aimlapi.com/v1/models?include=all',
    ]);
  });

  it('falls back to the curated catalog without a key (no network)', async () => {
    const f = vi.fn();
    const r = await fetchModels({ providerId: 'aimlapi', fetchImpl: f as unknown as typeof fetch });
    expect(f).not.toHaveBeenCalled();
    expect(r.models.map((m) => m.id)).toContain('openai/gpt-5.4-mini');
  });
});

describe('AI/ML API readiness probe', () => {
  it('sends every request (models + tool check) only to api.aimlapi.com', async () => {
    const f = vi.fn(async (url: string) => {
      if (String(url).endsWith('/models')) {
        return jsonResponse({ data: [{ id: 'openai/gpt-5.4-mini', type: 'openai/chat-completions' }] });
      }
      return jsonResponse({ choices: [{ message: { content: '' } }] });
    });
    const r = await runProbe({ providerId: 'aimlapi', apiKey: FAKE_KEY, modelId: 'openai/gpt-5.4-mini', fetchImpl: f as unknown as typeof fetch });
    expect(r.ok).toBe(true);
    const urls = (f.mock.calls as unknown as [string][]).map((c) => String(c[0]));
    expect(urls).toEqual([
      'https://api.aimlapi.com/v1/models',
      'https://api.aimlapi.com/v1/chat/completions',
    ]);
  });
});

describe('AI/ML API runtime adapter', () => {
  let tmpDir: string;
  let saved: string | undefined;
  beforeEach(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'aiden-aimlapi-'));
    saved = process.env.AIMLAPI_API_KEY;
  });
  afterEach(async () => {
    vi.unstubAllGlobals();
    if (saved === undefined) delete process.env.AIMLAPI_API_KEY;
    else process.env.AIMLAPI_API_KEY = saved;
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('resolves via the registry and posts chat completions to api.aimlapi.com with Bearer auth', async () => {
    process.env.AIMLAPI_API_KEY = FAKE_KEY;
    const fetchSpy = vi.fn(async () => jsonResponse({
      id: 'x', object: 'chat.completion',
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
    }));
    vi.stubGlobal('fetch', fetchSpy);
    const resolver = new RuntimeResolver(new CredentialResolver(path.join(tmpDir, 'auth.json')));
    const adapter = await resolver.resolve({ providerId: 'aimlapi', modelId: 'openai/gpt-5.4-mini' });
    expect(adapter.apiMode).toBe('chat_completions');
    const out = await adapter.call({ messages: [{ role: 'user', content: 'hi' }], tools: [], maxTokens: 8 });
    expect(out.content).toBe('ok');
    const chatCalls = (fetchSpy.mock.calls as unknown as [string, RequestInit][])
      .filter(([u]) => String(u).includes('/chat/completions'));
    expect(chatCalls.length).toBeGreaterThan(0);
    for (const [u, init] of chatCalls) {
      expect(String(u)).toBe('https://api.aimlapi.com/v1/chat/completions');
      const h = new Headers(init.headers as HeadersInit);
      expect(h.get('authorization')).toBe(`Bearer ${FAKE_KEY}`);
    }
    // The key never goes anywhere else.
    for (const [u, init] of fetchSpy.mock.calls as unknown as [string, RequestInit][]) {
      const h = new Headers((init?.headers ?? {}) as HeadersInit);
      if ((h.get('authorization') ?? '').includes(FAKE_KEY)) expect(hostOf(u)).toBe('api.aimlapi.com');
    }
  });
});

describe('AI/ML API web-search backend (opt-in)', () => {
  const okBody = {
    status: 'completed', is_error: false,
    output: { results: [{ url: 'https://example.com/a', title: 'A', snippet: 'alpha' }] },
  };

  it('is off with only the key set: no request, chat users are not billed for search', async () => {
    const env = { AIMLAPI_API_KEY: FAKE_KEY } as NodeJS.ProcessEnv;
    expect(isAimlapiSearchEnabled(env)).toBe(false);
    const f = vi.fn();
    expect(await searchViaAimlapi('q', undefined, env, f as unknown as typeof fetch)).toBeNull();
    expect(f).not.toHaveBeenCalled();
  });

  it('is off with the opt-in flag but no key', () => {
    expect(isAimlapiSearchEnabled({ AIDEN_WEB_SEARCH_AIMLAPI: '1' } as NodeJS.ProcessEnv)).toBe(false);
  });

  it('when enabled, runs web/search on the exact tools.aimlapi.com host and refuses redirects', async () => {
    const env = { AIMLAPI_API_KEY: FAKE_KEY, AIDEN_WEB_SEARCH_AIMLAPI: '1' } as NodeJS.ProcessEnv;
    const f = vi.fn(async () => jsonResponse(okBody));
    const r = await searchViaAimlapi('mcp spec', undefined, env, f as unknown as typeof fetch);
    expect(r?.success).toBe(true);
    expect(r?.method).toBe('aimlapi');
    expect(r?.results?.[0]).toMatchObject({ url: 'https://example.com/a', title: 'A', snippet: 'alpha' });
    expect(f).toHaveBeenCalledTimes(1);
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('https://tools.aimlapi.com/v1/tools/run');
    expect(AIMLAPI_TOOLS_RUN_URL).toBe('https://tools.aimlapi.com/v1/tools/run');
    expect(init.redirect).toBe('error');
    expect((init.headers as Record<string, string>).Authorization).toBe(`Bearer ${FAKE_KEY}`);
    expect(JSON.parse(String(init.body))).toEqual({ tool: 'web/search', input: { query: 'mcp spec', max_results: 8 } });
  });

  it('a redirect to another host fails closed (no result, no second request)', async () => {
    const env = { AIMLAPI_API_KEY: FAKE_KEY, AIDEN_WEB_SEARCH_AIMLAPI: '1' } as NodeJS.ProcessEnv;
    // Emulates fetch's redirect:'error' contract: a 3xx rejects instead of following.
    const f = vi.fn(async (_u: string, init: RequestInit) => {
      if (init.redirect === 'error') throw new TypeError('fetch failed: redirect mode is set to error');
      return jsonResponse(okBody);
    });
    expect(await searchViaAimlapi('q', undefined, env, f as unknown as typeof fetch)).toBeNull();
    expect(f).toHaveBeenCalledTimes(1);
  });

  it('returns null on a failed run so the chain falls through', async () => {
    const env = { AIMLAPI_API_KEY: FAKE_KEY, AIDEN_WEB_SEARCH_AIMLAPI: '1' } as NodeJS.ProcessEnv;
    const f = vi.fn(async () => jsonResponse({ status: 'failed', is_error: true, output: null }));
    expect(await searchViaAimlapi('q', undefined, env, f as unknown as typeof fetch)).toBeNull();
  });
});

describe('AI/ML API MCP catalog entry', () => {
  it('is a streamable OAuth entry on the exact mcp.aimlapi.com host, not one-tap until verified', () => {
    const e = findCatalogEntry('aimlapi');
    expect(e).toBeDefined();
    expect(MCP_CATALOG.filter((x) => x.slug === 'aimlapi')).toHaveLength(1);
    expect(e!.transport).toBe('streamable');
    expect(e!.auth).toBe('oauth');
    expect(e!.baseUrl).toBe('https://mcp.aimlapi.com/mcp');
    expect(hostOf(e!.baseUrl)).toBe('mcp.aimlapi.com');
    expect(e!.oauthVerified).toBe(false);
    expect(isConnectable(e!)).toBe(false);
    expect(e!.securityNotes).toMatch(/billed/);
  });

  it('writes no key or headers into the server config (OAuth via discovery + DCR)', () => {
    const raw = catalogEntryToRawConfig(findCatalogEntry('aimlapi')!);
    expect(raw).toEqual({ type: 'http', http: { baseUrl: 'https://mcp.aimlapi.com/mcp', transport: 'streamable' } });
  });
});
