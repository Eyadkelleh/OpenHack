import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import type { ReasoningEffort } from "../../harnesses/code-scanning/openai";
import type { ProviderModel } from "../../shared/providers";
import { runCli, subscriptionEnvironment, type CliRunner } from "../cli-process";
import { InvalidEnvelopeError, parseEnvelope, type Envelope } from "../cli-protocol";
import { KeyRejectedError } from "../models";
import { SubscriptionClient, type EnvelopeTurn, type SubscriptionOptions, type SubscriptionReadiness } from "../subscription";
import { prepareRuntime, supportedNode } from "./runtime";

export interface GrokBuildOptions extends SubscriptionOptions {
  /** Installs the runtime when needed and returns the sidecar's path. */
  prepare?: (signal: AbortSignal) => Promise<string>;
}

const ALLOWED_EVENTS = new Set(["status", "thinking", "assistant", "usage", "system", "summary"]);
const lineSchema = z.discriminatedUnion("type", [
  z.object({ type: z.literal("event"), kind: z.string() }),
  z.object({ type: z.literal("violation"), kind: z.string() }),
  z.object({ type: z.literal("error"), kind: z.string() }),
  z.object({
    type: z.literal("result"), status: z.string(), errorCode: z.string().optional(), text: z.string(), structured: z.unknown().optional(),
    usage: z.object({ input: z.number().nonnegative(), output: z.number().nonnegative(), cached: z.number().nonnegative() }),
  }),
  z.object({ type: z.literal("models"), models: z.array(z.object({ id: z.string().min(1).max(200), label: z.string().max(200) })) }),
]);
type SidecarLine = z.infer<typeof lineSchema>;

function parseLine(line: string): SidecarLine {
  try { return lineSchema.parse(JSON.parse(line)); } catch { throw new Error("Grok Build returned an invalid event; the scan was stopped."); }
}
const nativeTool = () => new Error("Grok Build attempted a native tool action. The scan was stopped.");
function sidecarError(kind: string): Error {
  switch (kind) {
    case "AuthenticationError": return new KeyRejectedError("Cursor rejected the Grok Build API key. Check it and try again.");
    case "RateLimitError": return new Error("Grok Build is rate limited. Try again shortly.");
    case "NetworkError": return new Error("Grok Build could not reach Cursor. Check the connection and try again.");
    case "ConfigurationError": return new Error("Grok Build refused the model settings. Choose another model.");
    case "RunLimitReachedError": return new Error("Grok Build stopped at its run limit; this pass is incomplete.");
    default: return new Error("Grok Build could not complete the request. Check the API key and model.");
  }
}

/**
 * The environment the sidecar runs in: the OS basics, with HOME and the
 * per-user config folders pointed at a private folder that is deleted after
 * the call. The SDK keeps transcripts and its agent store under HOME, so
 * nothing of the prompt outlives the call, and no Cursor rules, MCP servers or
 * settings of the user reach the agent.
 */
export function sidecarEnvironment(home: string, source: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const env = subscriptionEnvironment(source);
  for (const key of ["CODEX_HOME", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_SAFE_MODE", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"]) delete env[key];
  return {
    ...env, HOME: home, USERPROFILE: home, XDG_CONFIG_HOME: join(home, ".config"), XDG_DATA_HOME: join(home, ".local", "share"),
    APPDATA: join(home, "AppData", "Roaming"), LOCALAPPDATA: join(home, "AppData", "Local"),
  };
}

interface SidecarCall { runner: CliRunner; prepare: (signal: AbortSignal) => Promise<string>; signal: AbortSignal; timeoutMs?: number }

/** One sidecar process: the request (with the key) on stdin, JSON lines back. */
async function callSidecar(request: Record<string, unknown>, call: SidecarCall): Promise<SidecarLine> {
  const sidecar = await call.prepare(call.signal);
  const home = await mkdtemp(join(tmpdir(), "openhack-grok-home-"));
  try {
    const onStdoutLine = (line: string) => {
      if (!line.trim()) return;
      const parsed = parseLine(line);
      if (parsed.type === "violation" || (parsed.type === "event" && !ALLOWED_EVENTS.has(parsed.kind))) throw nativeTool();
    };
    const result = await call.runner({ command: "node", args: ["--no-warnings", sidecar], cwd: home, input: JSON.stringify(request), env: sidecarEnvironment(home), signal: call.signal, timeoutMs: call.timeoutMs, onStdoutLine })
      .catch(error => {
        call.signal.throwIfAborted();
        const message = error instanceof Error ? error.message : "";
        if (/native tool|invalid event/.test(message)) throw error;
        if (/timed out/.test(message)) throw new Error("Grok Build timed out; this pass is incomplete.");
        if (/exceeded its limit/.test(message)) throw new Error("Grok Build output exceeded its limit; this pass is incomplete.");
        throw new Error("Node could not run the Grok Build runtime. Install Node 22.13 or later.");
      });
    call.signal.throwIfAborted();
    const lines = result.stdout.split(/\r?\n/).filter(line => line.trim()).map(parseLine);
    if (lines.some(line => line.type === "violation" || (line.type === "event" && !ALLOWED_EVENTS.has(line.kind)))) throw nativeTool();
    const final = lines.findLast(line => line.type !== "event");
    if (final?.type === "error") throw sidecarError(final.kind);
    if (final?.type === "violation") throw nativeTool();
    if (!final || result.exitCode !== 0) throw sidecarError("Failed");
    return final;
  } finally { await rm(home, { recursive: true, force: true }); }
}

/** Node on PATH, new enough for @cursor/sdk. */
export async function probeGrokBuild(runner: CliRunner = runCli, signal: AbortSignal = new AbortController().signal): Promise<SubscriptionReadiness> {
  const missing = "Grok Build needs Node 22.13 or later. Install Node and try again.";
  try {
    const home = await mkdtemp(join(tmpdir(), "openhack-node-"));
    try {
      const result = await runner({ command: "node", args: ["--version"], cwd: home, env: sidecarEnvironment(home), signal, timeoutMs: 15_000 });
      const ready = result.exitCode === 0 && supportedNode(result.stdout);
      return { installed: true, authenticated: true, subscription: false, ready, message: ready ? "Connected through Grok Build with a Cursor API key." : missing };
    } finally { await rm(home, { recursive: true, force: true }); }
  } catch {
    signal.throwIfAborted();
    return { installed: false, authenticated: false, subscription: false, ready: false, message: missing };
  }
}

const defaultPrepare = (signal: AbortSignal) => prepareRuntime({ signal });

/** Models the key can use, Grok models first, then Cursor's order. */
export async function listGrokBuildModels(key: string | undefined, options: { runner?: CliRunner; prepare?: (signal: AbortSignal) => Promise<string>; signal?: AbortSignal } = {}): Promise<ProviderModel[]> {
  if (!key) throw new Error("Connect a Grok Build API key to list its models.");
  const signal = options.signal ?? new AbortController().signal;
  const final = await callSidecar({ action: "models", apiKey: key }, { runner: options.runner ?? runCli, prepare: options.prepare ?? defaultPrepare, signal, timeoutMs: 120_000 });
  if (final.type !== "models") throw sidecarError("Failed");
  const rank = (id: string) => id.startsWith("grok-") ? 0 : id === "default" ? 2 : 1;
  return final.models.map((model, index) => ({ model, index }))
    .sort((a, b) => rank(a.model.id) - rank(b.model.id) || a.index - b.index)
    .map(({ model }) => ({ id: model.id, label: model.label || model.id }));
}

/** Models without structured output can drift into prose; each turn may be asked again this many times. */
const FORMAT_RETRIES = 2;
const formatCorrection = (schema: string) => `Coordinator: your previous reply was not a valid response envelope, so it was discarded and nothing ran. Reply with exactly one JSON object and nothing else: no prose and no code fences. It must be {"response":{"kind":"tools","toolCalls":[...]}} to request source tools, or {"response":{"kind":"result","result":TASK_RESULT_OBJECT}} to finish, and it must match this JSON Schema:\n${schema}`;

/** The body of a reply that is exactly one fenced code block; any other text is returned unchanged. */
export function unfenced(text: string): string {
  const match = text.trim().match(/^```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```$/);
  return match && !match[1]!.includes("```") ? match[1]! : text;
}

/**
 * Grok Build models through @cursor/sdk. Each turn is a fresh local agent with
 * no built-in tools, no MCP, no settings and an empty in-memory file tree; it
 * answers in the same JSON envelope as Codex and Claude Code, and OpenHack
 * runs the source tools it asks for against its own snapshot.
 */
export class GrokBuildClient extends SubscriptionClient {
  protected provider = "grok-build" as const;
  private readonly prepare: (signal: AbortSignal) => Promise<string>;
  constructor(private readonly key: string, model: string, reasoning?: ReasoningEffort, options: GrokBuildOptions = {}) {
    super(model, reasoning, options);
    if (!key.trim()) throw new Error("Connect a Grok Build API key in Settings or set GROK_BUILD_API_KEY.");
    if (reasoning && !["low", "medium", "high", "xhigh"].includes(reasoning)) throw new Error("Grok Build reasoning must be low, medium, high, or xhigh.");
    this.prepare = options.prepare ?? defaultPrepare;
  }
  protected args(): string[] { return []; }
  protected probe(signal: AbortSignal): Promise<SubscriptionReadiness> { return probeGrokBuild(this.runner, signal); }
  protected async invoke<T>(turn: EnvelopeTurn<T>): Promise<Envelope<T>> {
    let prompt = turn.prompt;
    for (let attempt = 0; ; attempt++) {
      if (attempt > 0) { turn.signal.throwIfAborted(); await turn.beforeRequest?.(); turn.signal.throwIfAborted(); }
      try { return await this.attempt(turn, prompt); }
      catch (error) {
        if (!(error instanceof InvalidEnvelopeError)) throw error;
        if (attempt >= FORMAT_RETRIES) throw new Error(`Grok Build's ${this.model} model did not answer in OpenHack's response format, even after being asked again; this pass is incomplete. Choose a Grok, GPT or Claude model, which return structured output.`);
        prompt = `${turn.prompt}\n\n${formatCorrection(turn.schema)}`;
        if (Buffer.byteLength(prompt) > 8 * 1024 * 1024) throw new Error("Grok Build scan context exceeded its limit; this pass is incomplete.");
      }
    }
  }
  private async attempt<T>(turn: EnvelopeTurn<T>, prompt: string): Promise<Envelope<T>> {
    const final = await callSidecar(
      { action: "run", apiKey: this.key, model: this.model, ...(this.reasoning ? { reasoning: this.reasoning } : {}), prompt, outputSchema: JSON.parse(turn.schema) },
      { runner: this.runner, prepare: this.prepare, signal: turn.signal, timeoutMs: this.options.timeoutMs },
    );
    if (final.type !== "result") throw sidecarError("Failed");
    turn.onUsage(final.usage.input, final.usage.output, final.usage.cached);
    if (final.status !== "finished") {
      if (final.errorCode?.startsWith("structured_output")) throw new InvalidEnvelopeError("Grok Build returned invalid scanner output.");
      throw sidecarError(final.errorCode === "run_limit_reached" ? "RunLimitReachedError" : "Failed");
    }
    return parseEnvelope(final.structured, final.structured === undefined ? unfenced(final.text) : final.text, turn.taskSchema, turn.toolSet);
  }
}
