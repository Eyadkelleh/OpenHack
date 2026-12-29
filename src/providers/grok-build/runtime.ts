import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { lstat, mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { dataHome, isMissing, privateDirectory, processLock } from "../../core/files";
import { sidecarSource } from "./sidecar";

/** The @cursor/sdk release OpenHack runs. A new version needs new hashes below. */
export const SDK_VERSION = "1.7.0";

export interface RuntimePackage { name: string; version: string; integrity: string; os?: NodeJS.Platform; cpu?: string }
/**
 * Every package the runtime needs, with npm's published SHA-512. A download
 * that does not match is refused, so only these exact files are ever run.
 */
export const runtimePackages: readonly RuntimePackage[] = [
  { name: "@cursor/sdk", version: SDK_VERSION, integrity: "sha512-Okn8tzugWVbHpGp3FQSr/uQ2UInG7GN/aZeACIttKdYHUutRRCKxPH+Jqn45OuZWOYkibN448ycFibzuQRa8Dw==" },
  { name: "@cursor/sdk-darwin-arm64", version: SDK_VERSION, os: "darwin", cpu: "arm64", integrity: "sha512-LNPveqfN+F+kti1qEkMAY2hpnWRSjEPDnocV+EZl5ItM6ZpYgMNGnJFvuTENzjg/OhSKmn3GIQMptz6danwZHw==" },
  { name: "@cursor/sdk-darwin-x64", version: SDK_VERSION, os: "darwin", cpu: "x64", integrity: "sha512-3dGn/gh3tnE/NGnuv1jvqmUWONXdC+Rn/cMAmAP7rTXJkWK42Duh+KZC91Vw9m+LQtHb4+HURJGzZrgdnFm6uA==" },
  { name: "@cursor/sdk-linux-arm64", version: SDK_VERSION, os: "linux", cpu: "arm64", integrity: "sha512-iSNMTlUNm/Ibh82WA8bpYMHgFqJ36ZGLhgmYkiwUzort6IOn0oMOljvwyyh7zoQVOtcogqe+PZZQdZz0zvWZNQ==" },
  { name: "@cursor/sdk-linux-x64", version: SDK_VERSION, os: "linux", cpu: "x64", integrity: "sha512-zEVKicGNLAEDbeAKXMbX8NFOzQHaxEHLQkCuIe8oq49rh6AeAZNCfMqGcbaEqzI51Z4suPDVLGV4B2UHn2k7pw==" },
  { name: "@cursor/sdk-win32-x64", version: SDK_VERSION, os: "win32", cpu: "x64", integrity: "sha512-U78RlHlKYe0fqXnAav0G33tgKrw+SNb4bbRJYOMXy62wHB76m4d6tQjFrceZAwYd62ESNXFNLNy2lRpKpCgavQ==" },
  { name: "@statsig/client-core", version: "3.31.0", integrity: "sha512-SuxQD6TmVszPG7FoMKwTk/uyBuVFk7XnxI3T/E0uyb7PL7GNjONtfsoh+NqBBVUJVse0CUeSFfgJPoZy1ZOslQ==" },
  { name: "@statsig/js-client", version: "3.31.0", integrity: "sha512-LFa5E0LjT6sTfZv3sNGoyRLSZ1078+agdgOA+Vm1ecjG+KbSOfBLTW7hMwimrJ29slRwbYDzbtKaPJo/R37N2g==" },
  { name: "zod", version: "4.6.7", integrity: "sha512-g8W2D2kU6a8untc053fX1uVBKzM7yqAxW/3zwk83+6RyF2+SKOuV+c0wBDhUwzV1PaGapmZH+rmcUzPf+3CGwg==" },
];

/** The packages this machine needs: the shared ones and its own platform build. */
export function packagesFor(platform: NodeJS.Platform = process.platform, arch: string = process.arch): RuntimePackage[] {
  const selected = runtimePackages.filter(item => (!item.os || item.os === platform) && (!item.cpu || item.cpu === arch));
  if (!selected.some(item => item.os)) throw new Error("Grok Build has no runtime for this system.");
  return selected;
}

export const tarballUrl = (item: RuntimePackage) => `https://registry.npmjs.org/${item.name}/-/${item.name.split("/").pop()}-${item.version}.tgz`;

export interface RuntimeOptions {
  home?: string;
  fetcher?: (url: string, init: RequestInit) => Promise<Response>;
  /** Unpacks a verified tarball into a package folder. */
  unpack?: (archive: string, destination: string) => Promise<void>;
  signal?: AbortSignal;
  platform?: NodeJS.Platform;
  arch?: string;
  /** The packages to install in place of this machine's pinned set. */
  packages?: readonly RuntimePackage[];
}

const MAX_TARBALL_BYTES = 96 * 1024 * 1024;
const fingerprint = (packages: readonly RuntimePackage[]) => createHash("sha256").update(JSON.stringify({ packages, sidecar: sidecarSource })).digest("hex");
const pending = new Map<string, Promise<string>>();

/**
 * The runtime folder under the data folder, installed on first use: each
 * pinned tarball is downloaded, checked against its SHA-512 and unpacked into
 * a staging folder that is renamed into place only once it is complete.
 * Returns the sidecar's path.
 */
export function prepareRuntime(options: RuntimeOptions = {}): Promise<string> {
  const directory = join(dataHome(options.home), "runtimes", `grok-build-${SDK_VERSION}`);
  const existing = pending.get(directory);
  if (existing) return existing;
  const work = install(directory, options).finally(() => pending.delete(directory));
  pending.set(directory, work);
  return work;
}

async function install(directory: string, options: RuntimeOptions): Promise<string> {
  const packages = options.packages ?? packagesFor(options.platform, options.arch);
  const expected = fingerprint(packages);
  const sidecar = join(directory, "sidecar.mjs");
  if (await installed(directory) === expected) return sidecar;
  const runtimes = join(directory, "..");
  await privateDirectory(join(runtimes, ".."));
  await privateDirectory(runtimes);
  const release = await processLock(join(runtimes, "grok-build.lock"));
  try {
    if (await installed(directory) === expected) return sidecar;
    const staging = join(runtimes, `.grok-build-${crypto.randomUUID()}`);
    try {
      await privateDirectory(staging);
      for (const item of packages) {
        options.signal?.throwIfAborted();
        const archive = join(staging, "download.tgz");
        await download(item, archive, options);
        const destination = join(staging, "node_modules", ...item.name.split("/"));
        await mkdir(destination, { recursive: true });
        await (options.unpack ?? unpack)(archive, destination);
        await rm(archive, { force: true });
      }
      await writeFile(join(staging, "package.json"), `${JSON.stringify({ private: true, type: "module" })}\n`, { mode: 0o600 });
      await writeFile(join(staging, "sidecar.mjs"), sidecarSource, { mode: 0o600 });
      await writeFile(join(staging, "installed.txt"), `${expected}\n`, { mode: 0o600 });
      await rm(directory, { recursive: true, force: true });
      await rename(staging, directory);
    } catch (error) {
      await rm(staging, { recursive: true, force: true });
      throw error;
    }
    return sidecar;
  } finally { await release(); }
}

async function installed(directory: string): Promise<string | undefined> {
  try {
    const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink()) return undefined;
    return (await readFile(join(directory, "installed.txt"), "utf8")).trim();
  } catch (error) { if (isMissing(error)) return undefined; throw error; }
}

async function download(item: RuntimePackage, path: string, options: RuntimeOptions): Promise<void> {
  const signal = AbortSignal.any([options.signal ?? new AbortController().signal, AbortSignal.timeout(300_000)]);
  const failure = () => new Error("Could not download the Grok Build runtime. Check the connection and try again.");
  const response = await (options.fetcher ?? fetch)(tarballUrl(item), { redirect: "error", signal }).catch(() => { throw failure(); });
  if (!response.ok || !response.body) { await response.body?.cancel().catch(() => {}); throw failure(); }
  const hash = createHash("sha512"), chunks: Uint8Array[] = [];
  let size = 0;
  for await (const chunk of response.body as AsyncIterable<Uint8Array>) {
    size += chunk.byteLength;
    if (size > MAX_TARBALL_BYTES) throw failure();
    hash.update(chunk); chunks.push(chunk);
  }
  if (`sha512-${hash.digest("base64")}` !== item.integrity) throw new Error("A Grok Build runtime download did not match its published checksum, so it was not installed.");
  await writeFile(path, Buffer.concat(chunks), { mode: 0o600 });
}

/** npm tarballs keep everything under `package/`; the system tar unpacks it. */
function unpack(archive: string, destination: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn("tar", ["-xzf", archive, "-C", destination, "--strip-components=1"], { stdio: "ignore", windowsHide: true });
    child.once("error", () => reject(new Error("OpenHack needs the tar command to install the Grok Build runtime.")));
    child.once("exit", code => code === 0 ? resolve() : reject(new Error("Could not unpack the Grok Build runtime.")));
  });
}

/** Node 22.13 or later, which @cursor/sdk requires. */
export function supportedNode(version: string): boolean {
  const match = version.trim().match(/^v?(\d+)\.(\d+)\./);
  if (!match) return false;
  const [major, minor] = [Number(match[1]), Number(match[2])];
  return major > 22 || (major === 22 && minor >= 13);
}
