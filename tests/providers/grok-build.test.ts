import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import { effectiveCredentials, environmentVariable } from "../../src/core/credentials";
import type { AgentOptions } from "../../src/harnesses/code-scanning/openai";
import type { CliRequest, CliRunner } from "../../src/providers/cli-process";
import { GrokBuildClient, listGrokBuildModels, probeGrokBuild, sidecarEnvironment, unfenced } from "../../src/providers/grok-build/client";
import { packagesFor, prepareRuntime, supportedNode, type RuntimePackage } from "../../src/providers/grok-build/runtime";
import { sidecarSource } from "../../src/providers/grok-build/sidecar";
import { createClient } from "../../src/providers";
import { KeyRejectedError } from "../../src/providers/models";
import type { Settings } from "../../src/shared/contracts";
import { providerDefinitions } from "../../src/shared/providers";

const KEY = "crsr_secret-sensitive-fragment";
const SIDECAR = "/runtime/sidecar.mjs";
const prepare = async () => SIDECAR;
const schema = z.object({ summary: z.string() });
function options(overrides: Partial<AgentOptions<z.infer<typeof schema>>> = {}): AgentOptions<z.infer<typeof schema>> {
  return { name: "Review", prompt: "Review the supplied source.", schema, signal: new AbortController().signal, steps: 2, onUsage() {}, onEvent() {}, onTool() { return { source: "export const value = 1;" }; }, ...overrides };
}
const envelope = (value: unknown) => ({ response: { kind: "result", result: value } });
const event = (kind: string) => JSON.stringify({ type: "event", kind });
function result(structured: unknown, extra: Record<string, unknown> = {}) {
  return JSON.stringify({ type: "result", status: "finished", text: JSON.stringify(structured), structured, usage: { input: 13, output: 7, cached: 2 }, ...extra });
}
const output = (...lines: string[]) => lines.join("\n");

/** Answers `node --version`, then plays one sidecar output per request. */
function runner(outputs: string[], requests: CliRequest[] = [], version = "v22.24.0"): CliRunner {
  return async request => {
    requests.push(request);
    if (request.args.includes("--version")) return { stdout: `${version}\n`, stderr: "", exitCode: 0 };
    const stdout = outputs.shift();
    if (stdout === undefined) throw new Error("Unexpected request");
    for (const line of stdout.split("\n")) request.onStdoutLine?.(line);
    return { stdout, stderr: "", exitCode: 0 };
  };
}
const sidecarRequests = (requests: CliRequest[]) => requests.filter(request => request.args.includes(SIDECAR));
const exists = (path: string) => stat(path).then(() => true, () => false);

describe("Grok Build provider", () => {
  test("is a scan-only provider", () => {
    expect(providerDefinitions["grok-build"].pentests).toBe(false);
    expect(createClient({ provider: "grok-build", model: "grok-4.7" } as Settings, { "grok-build": KEY })).toBeInstanceOf(GrokBuildClient);
  });

  test("sends the key on stdin only, in a private home that is removed afterwards", async () => {
    const requests: CliRequest[] = [], events: unknown[] = [];
    const client = new GrokBuildClient(KEY, "grok-4.7", "high", { runner: runner([output(event("status"), event("thinking"), event("assistant"), result(envelope({ summary: "Checked" })))], requests), prepare });
    const answer = await client.run(options({ onEvent: item => { events.push(item); } }));
    expect(answer.summary).toBe("Checked");
    const [call] = sidecarRequests(requests);
    expect(call!.command).toBe("node");
    expect(call!.args).toEqual(["--no-warnings", SIDECAR]);
    const input = JSON.parse(call!.input!);
    expect(input).toMatchObject({ action: "run", apiKey: KEY, model: "grok-4.7", reasoning: "high" });
    expect(input.prompt).not.toContain(KEY);
    expect(input.outputSchema.type).toBe("object");
    expect(JSON.stringify(call!.args)).not.toContain(KEY);
    expect(JSON.stringify(call!.env)).not.toContain(KEY);
    expect(JSON.stringify(events)).not.toContain(KEY);
    expect(call!.env.HOME).toBe(call!.cwd);
    expect(call!.cwd.startsWith(tmpdir())).toBe(true);
    expect(await exists(call!.cwd)).toBe(false);
  });

  test("reports usage and runs requested source tools in OpenHack", async () => {
    const requests: CliRequest[] = [], tools: string[] = [];
    const usage: number[][] = [];
    const request = { response: { kind: "tools", toolCalls: [{ name: "read_file", args: { path: "app.ts", start: 1 } }] } };
    const client = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([output(result(request)), output(result(envelope({ summary: "Read" })))], requests), prepare });
    const answer = await client.run(options({ onUsage: (input, out, cached) => { usage.push([input, out, cached ?? 0]); }, onTool: name => { tools.push(name); return { source: "const a = 1;" }; } }));
    expect(answer.summary).toBe("Read");
    expect(tools).toEqual(["read_file"]);
    expect(usage).toEqual([[13, 7, 2], [13, 7, 2]]);
    const second = JSON.parse(sidecarRequests(requests)[1]!.input!);
    expect(second.prompt).toContain("const a = 1;");
    expect(second.reasoning).toBeUndefined();
  });

  test("stops on any native tool activity", async () => {
    for (const stdout of [output(event("status"), JSON.stringify({ type: "violation", kind: "tool_call" })), output(event("tool_call"), result(envelope({ summary: "x" }))), output(event("task"))]) {
      const client = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([stdout]), prepare });
      await expect(client.run(options())).rejects.toThrow("native tool");
    }
    const quiet: CliRunner = async request => request.args.includes("--version")
      ? { stdout: "v22.24.0", stderr: "", exitCode: 0 }
      : { stdout: output(event("tool_call"), result(envelope({ summary: "x" }))), stderr: "", exitCode: 0 };
    await expect(new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: quiet, prepare }).run(options())).rejects.toThrow("native tool");
  });

  test("refuses output it cannot parse", async () => {
    const client = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([output("not json")]), prepare });
    await expect(client.run(options())).rejects.toThrow("invalid event");
  });

  test("turns sidecar errors into fixed messages", async () => {
    const rejected = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([JSON.stringify({ type: "error", kind: "AuthenticationError" })]), prepare });
    const error = await rejected.run(options()).catch(caught => caught);
    expect(error).toBeInstanceOf(KeyRejectedError);
    expect(String(error.message)).not.toContain(KEY);
    const limited = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([JSON.stringify({ type: "error", kind: "RateLimitError" })]), prepare });
    await expect(limited.run(options())).rejects.toThrow("rate limited");
    const failed = () => result(null, { status: "error", errorCode: "structured_output_invalid", structured: undefined, text: "" });
    const invalid = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([failed(), failed(), failed()]), prepare });
    await expect(invalid.run(options())).rejects.toThrow("response format");
  });

  test("needs a key, a valid reasoning level and Node 22.13 or later", async () => {
    expect(() => new GrokBuildClient(" ", "grok-4.7")).toThrow("GROK_BUILD_API_KEY");
    expect(() => new GrokBuildClient(KEY, "grok-4.7", "minimal")).toThrow("reasoning");
    const requests: CliRequest[] = [];
    const old = new GrokBuildClient(KEY, "grok-4.7", undefined, { runner: runner([], requests, "v20.11.0"), prepare });
    await expect(old.run(options())).rejects.toThrow("Node 22.13");
    expect(sidecarRequests(requests)).toHaveLength(0);
    const missing: CliRunner = async () => { throw new Error("spawn node ENOENT"); };
    expect((await probeGrokBuild(missing)).ready).toBe(false);
    expect((await probeGrokBuild(runner([]))).ready).toBe(true);
    expect(supportedNode("v22.13.0")).toBe(true);
    expect(supportedNode("v24.1.0")).toBe(true);
    expect(supportedNode("v22.12.9")).toBe(false);
    expect(supportedNode("garbage")).toBe(false);
  });

  test("lists Grok models first and Auto last", async () => {
    const requests: CliRequest[] = [];
    const models = JSON.stringify({ type: "models", models: [{ id: "default", label: "Auto" }, { id: "claude-opus-5-5", label: "Opus" }, { id: "grok-4.7", label: "Grok 4.7" }, { id: "gpt-6.2", label: "" }] });
    const listed = await listGrokBuildModels(KEY, { runner: runner([models], requests), prepare });
    expect(listed.map(model => model.id)).toEqual(["grok-4.7", "claude-opus-5-5", "gpt-6.2", "default"]);
    expect(listed[2]!.label).toBe("gpt-6.2");
    expect(JSON.parse(sidecarRequests(requests)[0]!.input!)).toEqual({ action: "models", apiKey: KEY });
    await expect(listGrokBuildModels(undefined, { runner: runner([]), prepare })).rejects.toThrow("API key");
  });

  test("keeps keys and user config out of the sidecar environment", () => {
    const env = sidecarEnvironment("/private/home", { HOME: "/home/user", PATH: "/bin", CURSOR_API_KEY: KEY, GROK_BUILD_API_KEY: KEY, OPENAI_API_KEY: "x", NODE_OPTIONS: "--require bad", CODEX_HOME: "/codex", XDG_CONFIG_HOME: "/home/user/.config" });
    expect(JSON.stringify(env)).not.toContain(KEY);
    for (const key of ["OPENAI_API_KEY", "NODE_OPTIONS", "CODEX_HOME"]) expect(env[key]).toBeUndefined();
    expect(env.HOME).toBe("/private/home");
    expect(env.XDG_CONFIG_HOME).toBe(join("/private/home", ".config"));
  });

  test("reads GROK_BUILD_API_KEY, then CURSOR_API_KEY, then the saved key", () => {
    expect(effectiveCredentials({ "grok-build": "saved" }, {})["grok-build"]).toBe("saved");
    expect(effectiveCredentials({ "grok-build": "saved" }, { CURSOR_API_KEY: "cursor" })["grok-build"]).toBe("cursor");
    expect(effectiveCredentials({}, { CURSOR_API_KEY: "cursor", GROK_BUILD_API_KEY: "grok" })["grok-build"]).toBe("grok");
    expect(environmentVariable("grok-build", { CURSOR_API_KEY: "cursor" })).toBe("CURSOR_API_KEY");
    expect(environmentVariable("openai", { OPENAI_API_KEY: "key" })).toBe("OPENAI_API_KEY");
    expect(environmentVariable("grok-build", {})).toBeUndefined();
  });

  test("the sidecar asks for no tools and reports only error class names", () => {
    expect(sidecarSource).toContain("tools: []");
    expect(sidecarSource).toContain("emptyFs()");
    expect(sidecarSource).toContain("settingSources: []");
    expect(sidecarSource).not.toMatch(/\.message\b/);
  });
});

describe("Grok Build answers in the wrong format", () => {
  const prose = (text: string) => JSON.stringify({ type: "result", status: "finished", text, usage: { input: 5, output: 3, cached: 1 } });

  test("asks again after prose, with the envelope restated, and counts every attempt's usage", async () => {
    const requests: CliRequest[] = [], usage: number[][] = [];
    let budgetChecks = 0;
    const client = new GrokBuildClient(KEY, "composer-2.5", undefined, { runner: runner([prose("Sure! The file exports a constant."), result(envelope({ summary: "Checked" }))], requests), prepare });
    const answer = await client.run(options({ onUsage: (input, out, cached) => { usage.push([input, out, cached ?? 0]); }, beforeRequest: async () => { budgetChecks++; } }));
    expect(answer.summary).toBe("Checked");
    const [first, second] = sidecarRequests(requests).map(request => JSON.parse(request.input!));
    expect(second.prompt.startsWith(first.prompt)).toBe(true);
    expect(second.prompt).toContain("not a valid response envelope");
    expect(second.prompt).toContain('"kind":"result"');
    expect(usage).toEqual([[5, 3, 1], [13, 7, 2]]);
    expect(budgetChecks).toBe(2);
  });

  test("accepts an envelope in a single code fence, still validated", async () => {
    const fenced = (value: unknown) => prose("```json\n" + JSON.stringify(value) + "\n```");
    const requests: CliRequest[] = [];
    const answer = await new GrokBuildClient(KEY, "kimi-k2.7-code", undefined, { runner: runner([fenced(envelope({ summary: "Fenced" }))], requests), prepare }).run(options());
    expect(answer.summary).toBe("Fenced");
    expect(sidecarRequests(requests)).toHaveLength(1);
    expect(unfenced("Here it is:\n```json\n{}\n```")).toBe("Here it is:\n```json\n{}\n```");
    expect(unfenced("```\n{}\n```\n```\n{}\n```")).toBe("```\n{}\n```\n```\n{}\n```");
    const wrong = new GrokBuildClient(KEY, "kimi-k2.7-code", undefined, { runner: runner([fenced({ answer: 1 }), fenced({ answer: 2 }), fenced({ answer: 3 })]), prepare });
    await expect(wrong.run(options())).rejects.toThrow("response format");
  });

  test("gives up after two retries with a message that names Grok Build and suggests a structured model", async () => {
    const requests: CliRequest[] = [];
    const client = new GrokBuildClient(KEY, "gemini-3-pro", undefined, { runner: runner([prose("one"), prose("two"), prose("three"), prose("four")], requests), prepare });
    const error = await client.run(options()).then(() => new Error("resolved"), (caught: Error) => caught);
    expect(error.message).toContain("Grok Build");
    expect(error.message).toContain("gemini-3-pro");
    expect(error.message).toContain("Grok, GPT or Claude");
    expect(error.message).not.toContain("Subscription CLI");
    expect(sidecarRequests(requests)).toHaveLength(3);
  });

  test("stops retrying when the scan is cancelled or out of budget", async () => {
    const controller = new AbortController(), requests: CliRequest[] = [];
    let calls = 0;
    const cancelling: CliRunner = async request => {
      requests.push(request);
      if (request.args.includes("--version")) return { stdout: "v22.24.0", stderr: "", exitCode: 0 };
      if (++calls === 2) { controller.abort(); throw new Error("Subscription CLI request cancelled."); }
      return { stdout: prose("prose"), stderr: "", exitCode: 0 };
    };
    await expect(new GrokBuildClient(KEY, "composer-2.5", undefined, { runner: cancelling, prepare }).run(options({ signal: controller.signal }))).rejects.toThrow();
    expect(controller.signal.aborted).toBe(true);
    expect(sidecarRequests(requests)).toHaveLength(2);
    const budget: CliRequest[] = [];
    let checks = 0;
    const spent = new GrokBuildClient(KEY, "composer-2.5", undefined, { runner: runner([prose("prose"), prose("prose")], budget), prepare });
    await expect(spent.run(options({ beforeRequest: async () => { if (++checks === 2) throw new Error("Scan spend limit reached."); } }))).rejects.toThrow("spend limit");
    expect(sidecarRequests(budget)).toHaveLength(1);
  });

  test("leaves invalid source-tool arguments to the shared source correction", async () => {
    const requests: CliRequest[] = [];
    const bad = { response: { kind: "tools", toolCalls: [{ name: "read_file", args: { path: "app.ts", start: 0 } }] } };
    const client = new GrokBuildClient(KEY, "composer-2.5", undefined, { runner: runner([result(bad), result(envelope({ summary: "Fixed" }))], requests), prepare });
    expect((await client.run(options())).summary).toBe("Fixed");
    const second = JSON.parse(sidecarRequests(requests)[1]!.input!).prompt as string;
    expect(second).toContain("source request batch was rejected");
    expect(second).not.toContain("not a valid response envelope");
  });

  test("never retries native tool activity, a rejected key or unreadable output", async () => {
    const cases: [string, string | (new (...args: never[]) => Error)][] = [
      [output(prose("prose"), JSON.stringify({ type: "violation", kind: "tool_call" })), "native tool"],
      [output(event("tool_call"), prose("prose")), "native tool"],
      [JSON.stringify({ type: "error", kind: "AuthenticationError" }), KeyRejectedError],
      ["not json", "invalid event"],
    ];
    for (const [stdout, expected] of cases) {
      const requests: CliRequest[] = [];
      const client = new GrokBuildClient(KEY, "composer-2.5", undefined, { runner: runner([stdout, result(envelope({ summary: "x" }))], requests), prepare });
      const error = await client.run(options()).then(() => new Error("resolved"), (caught: Error) => caught);
      if (typeof expected === "string") expect(error.message).toContain(expected); else expect(error).toBeInstanceOf(expected);
      expect(sidecarRequests(requests)).toHaveLength(1);
    }
  });
});

describe("Grok Build runtime", () => {
  const bytes = new TextEncoder().encode("fake tarball");
  const fake: RuntimePackage = { name: "@fake/sdk", version: "1.0.0", integrity: `sha512-${createHash("sha512").update(bytes).digest("base64")}` };
  const unpack = async (archive: string, destination: string) => { await writeFile(join(destination, "index.js"), await readFile(archive)); };

  test("installs verified packages once and reuses them", async () => {
    const home = await mkdtemp(join(tmpdir(), "openhack-runtime-"));
    try {
      const urls: string[] = [];
      const fetcher = async (url: string, init: RequestInit) => { urls.push(url); expect(init.redirect).toBe("error"); return new Response(bytes); };
      const sidecar = await prepareRuntime({ home, fetcher, unpack, packages: [fake] });
      expect(await readFile(sidecar, "utf8")).toBe(sidecarSource);
      expect(await readFile(join(sidecar, "..", "node_modules", "@fake", "sdk", "index.js"), "utf8")).toBe("fake tarball");
      expect(urls).toEqual(["https://registry.npmjs.org/@fake/sdk/-/sdk-1.0.0.tgz"]);
      expect(await prepareRuntime({ home, fetcher, unpack, packages: [fake] })).toBe(sidecar);
      expect(urls).toHaveLength(1);
      if (process.platform !== "win32") expect((await stat(join(sidecar, ".."))).mode & 0o077).toBe(0);
    } finally { await rm(home, { recursive: true, force: true }); }
  });

  test("refuses a download that does not match its checksum", async () => {
    const home = await mkdtemp(join(tmpdir(), "openhack-runtime-"));
    try {
      const fetcher = async () => new Response(new TextEncoder().encode("tampered"));
      await expect(prepareRuntime({ home, fetcher, unpack, packages: [fake] })).rejects.toThrow("checksum");
      await expect(prepareRuntime({ home, fetcher: async () => new Response(null, { status: 404 }), unpack, packages: [fake] })).rejects.toThrow("download");
    } finally { await rm(home, { recursive: true, force: true }); }
  });

  test("pins one platform build per system", () => {
    expect(packagesFor("linux", "x64").map(item => item.name)).toContain("@cursor/sdk-linux-x64");
    expect(packagesFor("linux", "x64").filter(item => item.os)).toHaveLength(1);
    expect(() => packagesFor("freebsd", "x64")).toThrow("no runtime");
  });
});
