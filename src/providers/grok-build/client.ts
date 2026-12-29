import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import type { ReasoningEffort } from "../../harnesses/code-scanning/openai";
import type { ProviderModel } from "../../shared/providers";
import { runCli, subscriptionEnvironment, type CliRunner } from "../cli-process";
import { parseEnvelope, type Envelope } from "../cli-protocol";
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

/** Sidecar output that shows, or could hide, the model acting on its own. */
export class UnsafeSidecarOutput extends Error {}
/** The model tried to act on its own (a tool, shell, file or fetch event): the call was stopped. */
export class NativeToolError extends UnsafeSidecarOutput {
  constructor() { super("Grok Build attempted a native tool action. The scan was stopped."); this.name = "NativeToolError"; }
}
/** A line OpenHack could not read, so could not check: treated like a native action. */
export class InvalidSidecarEvent extends UnsafeSidecarOutput {
  constructor() { super("Grok Build returned an invalid event; the scan was stopped."); this.name = "InvalidSidecarEvent"; }
}
function parseLine(line: string): SidecarLine {
  try { return lineSchema.parse(JSON.parse(line)); } catch { throw new InvalidSidecarEvent(); }
}
const nativeTool = () => new NativeToolError();
export function sidecarError(kind: string): Error {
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

export interface SidecarCall {
  runner: CliRunner; prepare: (signal: AbortSignal) => Promise<string>; signal: AbortSignal; timeoutMs?: number;
  /** Called once, while the line is read, for output that shows or could hide a native action. */
  onUnsafe?: (error: UnsafeSidecarOutput) => void;
}
export type { SidecarLine };

/**
 * One sidecar process: the request (with the key) on stdin, JSON lines back.
 * Unsafe output wins over every other outcome, including a cancelled or timed-out call.
 */
export async function callSidecar(request: Record<string, unknown>, call: SidecarCall): Promise<SidecarLine> {
  const sidecar = await call.prepare(call.signal);
  const home = await mkdtemp(join(tmpdir(), "openhack-grok-home-"));
  let unsafe: UnsafeSidecarOutput | undefined;
  const flag = (error: UnsafeSidecarOutput) => {
    if (!unsafe) { unsafe = error; call.onUnsafe?.(error); }
    return unsafe;
  };
  const check = (line: string): SidecarLine => {
    let parsed: SidecarLine;
    try { parsed = parseLine(line); } catch (error) { throw flag(error as InvalidSidecarEvent); }
    if (parsed.type === "violation" || (parsed.type === "event" && !ALLOWED_EVENTS.has(parsed.kind))) throw flag(nativeTool());
    return parsed;
  };
  try {
    const onStdoutLine = (line: string) => { if (line.trim()) check(line); };
    const result = await call.runner({ command: "node", args: ["--no-warnings", sidecar], cwd: home, input: JSON.stringify(request), env: sidecarEnvironment(home), signal: call.signal, timeoutMs: call.timeoutMs, onStdoutLine })
      .catch(error => {
        if (unsafe) throw unsafe;
        call.signal.throwIfAborted();
        const message = error instanceof Error ? error.message : "";
        if (/timed out/.test(message)) throw new Error("Grok Build timed out; this pass is incomplete.");
        if (/exceeded its limit/.test(message)) throw new Error("Grok Build output exceeded its limit; this pass is incomplete.");
        if (/could not start/.test(message)) throw new Error("Node could not run the Grok Build runtime. Install Node 22.13 or later.");
        throw new Error("The Grok Build runtime failed; this pass is incomplete.");
      });
    const lines = result.stdout.split(/\r?\n/).filter(line => line.trim()).map(check);
    if (unsafe) throw unsafe;
    call.signal.throwIfAborted();
    const final = lines.findLast(line => line.type !== "event");
    if (final?.type === "error") throw sidecarError(final.kind);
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
    const final = await callSidecar(
      { action: "run", apiKey: this.key, model: this.model, ...(this.reasoning ? { reasoning: this.reasoning } : {}), prompt: turn.prompt, outputSchema: JSON.parse(turn.schema) },
      { runner: this.runner, prepare: this.prepare, signal: turn.signal, timeoutMs: this.options.timeoutMs },
    );
    if (final.type !== "result") throw sidecarError("Failed");
    turn.onUsage(final.usage.input, final.usage.output, final.usage.cached);
    if (final.status !== "finished") {
      if (final.errorCode?.startsWith("structured_output")) throw new Error("Grok Build returned invalid scanner output; this pass is incomplete.");
      throw sidecarError(final.errorCode === "run_limit_reached" ? "RunLimitReachedError" : "Failed");
    }
    return parseEnvelope(final.structured, final.text, turn.taskSchema, turn.toolSet);
  }
}
