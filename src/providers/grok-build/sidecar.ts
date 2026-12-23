/**
 * The program OpenHack runs with Node inside the Grok Build runtime folder. It
 * reads one request as JSON on stdin (the key never goes in argv or the
 * environment), runs one model turn on an @cursor/sdk local agent with every
 * built-in tool, MCP server, setting source and host file removed, and prints
 * JSON lines: `event` for each stream event (its type only), then one of
 * `result`, `models`, `violation` or `error`. Errors carry a class name, never
 * the SDK's message, which can quote the prompt.
 */
export const sidecarSource = String.raw`import { Agent, Cursor, configureCursorSdk, emptyFs } from "@cursor/sdk";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const ALLOWED_EVENTS = new Set(["status", "thinking", "assistant", "usage", "system", "summary"]);
const NO_TOOLS = ["shell", "read", "edit", "grep", "glob", "ls", "task", "mcp", "webSearch", "webFetch", "delete", "readLints", "semSearch", "generateImage", "applyAgentDiff", "updateTodos", "readTodos", "askQuestion", "await"];
const REASONING_PARAMS = ["reasoning_effort", "effort", "reasoning"];
const STRUCTURED = /^(grok|gpt|claude)/;
const ERRORS = new Set(["AuthenticationError", "RateLimitError", "ConfigurationError", "NetworkError", "RunLimitReachedError", "FeatureUnavailableError", "UnknownAgentError", "AgentNotFoundError"]);

const print = value => process.stdout.write(JSON.stringify(value) + "\n");
const fail = (kind, code = 1) => { print({ type: "error", kind }); process.exitCode = code; };

async function readRequest() {
  let text = "";
  process.stdin.setEncoding("utf8");
  for await (const chunk of process.stdin) text += chunk;
  return JSON.parse(text);
}

async function selection(apiKey, model, reasoning) {
  if (!reasoning) return { id: model };
  const listed = (await Cursor.models.list({ apiKey })).find(item => item.id === model);
  const parameter = listed?.parameters?.find(item => REASONING_PARAMS.includes(item.id) && item.values.some(option => option.value === reasoning));
  return parameter ? { id: model, params: [{ id: parameter.id, value: reasoning }] } : { id: model };
}

async function run(request) {
  const cwd = mkdtempSync(join(tmpdir(), "openhack-grok-"));
  let agent;
  try {
    agent = await Agent.create({
      apiKey: request.apiKey,
      model: await selection(request.apiKey, request.model, request.reasoning),
      tools: [],
      disallowedTools: NO_TOOLS,
      mcpServers: {},
      local: { cwd, fs: emptyFs(), settingSources: [] },
    });
    const run = await agent.send(request.prompt, STRUCTURED.test(request.model) && request.outputSchema ? { outputSchema: request.outputSchema } : {});
    for await (const event of run.stream()) {
      if (!ALLOWED_EVENTS.has(event.type)) {
        print({ type: "violation", kind: String(event.type).slice(0, 40) });
        await run.cancel().catch(() => {});
        process.exitCode = 3;
        return;
      }
      print({ type: "event", kind: event.type });
    }
    const result = await run.wait();
    const usage = result.usage ?? {};
    print({
      type: "result",
      status: result.status,
      ...(result.error?.code ? { errorCode: String(result.error.code).slice(0, 60) } : {}),
      text: typeof result.result === "string" ? result.result : "",
      ...(result.structuredOutput !== undefined ? { structured: result.structuredOutput } : {}),
      usage: { input: usage.inputTokens ?? 0, output: usage.outputTokens ?? 0, cached: usage.cacheReadTokens ?? 0 },
    });
  } finally {
    agent?.close();
    rmSync(cwd, { recursive: true, force: true });
  }
}

async function models(request) {
  const listed = await Cursor.models.list({ apiKey: request.apiKey });
  print({ type: "models", models: listed.map(item => ({ id: item.id, label: item.displayName || item.id })) });
}

try {
  configureCursorSdk({ local: { diagnosticLogs: false } });
  const request = await readRequest();
  if (request.action === "models") await models(request);
  else if (request.action === "run") await run(request);
  else fail("BadRequest", 2);
} catch (error) {
  fail(ERRORS.has(error?.name) ? error.name : "Failed");
}
`;
