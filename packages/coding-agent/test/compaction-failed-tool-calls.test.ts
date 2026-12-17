import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type AgentMessage, type RunToolCallOptions, runToolCall } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxToolCall, type ToolCall, type ToolResultMessage } from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it } from "vitest";
import {
	computeFileLists,
	DEFAULT_COMPACTION_SETTINGS,
	estimateTokens,
	prepareBranchEntries,
	prepareCompaction,
} from "../src/core/compaction/index.ts";
import type { SessionEntry } from "../src/core/session-manager.ts";
import { createEditTool } from "../src/core/tools/edit.ts";
import { createReadTool } from "../src/core/tools/read.ts";

const tempDirs: string[] = [];

afterEach(async () => {
	await Promise.all(tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

async function createTempDir(): Promise<string> {
	const dir = await mkdtemp(join(tmpdir(), "pi-compaction-failed-calls-"));
	tempDirs.push(dir);
	return dir;
}

function toolUse(...calls: ToolCall[]): AgentMessage {
	return fauxAssistantMessage(calls, { stopReason: "toolUse" });
}

function result(toolCall: ToolCall, isError: boolean): ToolResultMessage {
	return { role: "toolResult", toolCallId: toolCall.id, toolName: toolCall.name, content: [], isError, timestamp: 0 };
}

/** Runs `toolCall` with the agent loop's tool execution and returns the messages a session records. */
async function run(
	toolCall: ToolCall,
	options: Omit<RunToolCallOptions, "assistantMessage" | "context">,
): Promise<AgentMessage[]> {
	const assistantMessage = fauxAssistantMessage(toolCall, { stopReason: "toolUse" });
	const outcome = await runToolCall(toolCall, { ...options, assistantMessage, context: { messages: [] } });
	return [assistantMessage, { ...result(toolCall, outcome.isError), content: outcome.result.content }];
}

function toEntries(messages: AgentMessage[]): SessionEntry[] {
	return messages.map((message, index) => ({
		type: "message",
		id: `m${index}`,
		parentId: index === 0 ? null : `m${index - 1}`,
		timestamp: new Date(index).toISOString(),
		message,
	}));
}

/** The file lists of a compaction that summarizes `messages` and keeps a user message after them. */
function fileLists(messages: AgentMessage[]): { readFiles: string[]; modifiedFiles: string[] } {
	const kept: AgentMessage = { role: "user", content: "next", timestamp: 0 };
	const preparation = prepareCompaction(toEntries([...messages, kept]), {
		...DEFAULT_COMPACTION_SETTINGS,
		keepRecentTokens: estimateTokens(kept),
	});
	expect(preparation?.messagesToSummarize).toHaveLength(messages.length);
	return computeFileLists(preparation!.fileOps);
}

describe("compaction file lists with failed tool calls", () => {
	it("leaves out a read that failed", async () => {
		const dir = await createTempDir();
		await writeFile(join(dir, "found.ts"), "export const found = 1;\n");
		const tools = [createReadTool(dir)];

		const found = await run(fauxToolCall("read", { path: "found.ts" }), { tools });
		const missing = await run(fauxToolCall("read", { path: "missing.ts" }), { tools });

		expect(missing[1]).toMatchObject({ isError: true });
		expect(fileLists([...found, ...missing])).toEqual({ readFiles: ["found.ts"], modifiedFiles: [] });
	});

	it("keeps an edit that was aborted after its write", async () => {
		const dir = await createTempDir();
		await writeFile(join(dir, "a.ts"), "const value = 1;\n");
		const controller = new AbortController();
		const edit = createEditTool(dir, {
			operations: {
				access: async () => {},
				readFile: (path) => readFile(path),
				writeFile: async (path, content) => {
					await writeFile(path, content, "utf-8");
					controller.abort();
				},
			},
		});

		const messages = await run(fauxToolCall("edit", { path: "a.ts", edits: [{ oldText: "1", newText: "2" }] }), {
			tools: [edit],
			signal: controller.signal,
		});

		expect(messages[1]).toMatchObject({ isError: true });
		expect(await readFile(join(dir, "a.ts"), "utf-8")).toBe("const value = 2;\n");
		expect(fileLists(messages)).toEqual({ readFiles: [], modifiedFiles: ["a.ts"] });
	});

	it("keeps an edit that an afterToolCall hook marked as failed", async () => {
		const dir = await createTempDir();
		await writeFile(join(dir, "a.ts"), "const value = 1;\n");

		const messages = await run(fauxToolCall("edit", { path: "a.ts", edits: [{ oldText: "1", newText: "2" }] }), {
			tools: [createEditTool(dir)],
			afterToolCall: async () => ({ isError: true }),
		});

		expect(messages[1]).toMatchObject({ isError: true });
		expect(await readFile(join(dir, "a.ts"), "utf-8")).toBe("const value = 2;\n");
		expect(fileLists(messages)).toEqual({ readFiles: [], modifiedFiles: ["a.ts"] });
	});

	it("matches a result to the call in its own turn when ids repeat", () => {
		const missing = fauxToolCall("read", { path: "missing.ts" }, { id: "call_0" });
		const found = fauxToolCall("read", { path: "found.ts" }, { id: "call_0" });

		const lists = fileLists([toolUse(missing), result(missing, true), toolUse(found), result(found, false)]);

		expect(lists.readFiles).toEqual(["found.ts"]);
	});

	it("keeps reads whose results cannot be told apart", () => {
		// Calls without an id from the provider are stored with an empty id.
		const first = fauxToolCall("read", { path: "a.ts" }, { id: "" });
		const second = fauxToolCall("read", { path: "b.ts" }, { id: "" });

		const lists = fileLists([toolUse(first, second), result(first, true), result(second, false)]);

		expect(lists.readFiles).toEqual(["a.ts", "b.ts"]);
	});

	it("matches each result to one call when a context edit hides a response", () => {
		const found = fauxToolCall("read", { path: "found.ts" }, { id: "call_0" });
		const hidden = fauxToolCall("read", { path: "missing.ts" }, { id: "call_0" });
		const entries = toEntries([toolUse(found), result(found, false), toolUse(hidden), result(hidden, true)]);
		entries.push({
			type: "context_edit",
			id: "e1",
			parentId: "m3",
			timestamp: new Date(4).toISOString(),
			targetId: "m2",
			replacement: null,
		});

		expect(computeFileLists(prepareBranchEntries(entries).fileOps).readFiles).toEqual(["found.ts"]);
	});

	it("leaves out a nested read that failed and keeps a nested edit that failed", () => {
		const script = fauxToolCall("codemode", { code: "" });

		const lists = fileLists([
			toolUse(script),
			{
				...result(script, false),
				nestedCalls: {
					calls: [
						{ id: "n1", name: "read", arguments: { path: "found.ts" }, status: "ok" },
						{ id: "n2", name: "read", arguments: { path: "missing.ts" }, status: "error" },
						{ id: "n3", name: "edit", arguments: { path: "a.ts", edits: [] }, status: "error" },
					],
					complete: true,
				},
			},
		]);

		expect(lists).toEqual({ readFiles: ["found.ts"], modifiedFiles: ["a.ts"] });
	});

	it("applies to the prefix of a split turn", () => {
		const missing = fauxToolCall("read", { path: "missing.ts" });
		const edit = fauxToolCall("edit", { path: "a.ts", edits: [] });
		const big = fauxToolCall("read", { path: "big.ts" });
		const entries = toEntries([
			{ role: "user", content: "old task", timestamp: 0 },
			fauxAssistantMessage("done"),
			{ role: "user", content: "current task", timestamp: 0 },
			toolUse(missing, edit),
			result(missing, true),
			result(edit, false),
			toolUse(big),
			{ ...result(big, false), content: [{ type: "text", text: "x".repeat(8000) }] },
		]);

		const preparation = prepareCompaction(entries, { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens: 1000 });

		expect(preparation?.isSplitTurn).toBe(true);
		expect(computeFileLists(preparation!.fileOps)).toEqual({ readFiles: [], modifiedFiles: ["a.ts"] });
	});

	it("applies to branch summaries, up to the message that does not fit the budget", () => {
		const missing = fauxToolCall("read", { path: "missing.ts" });
		const found = fauxToolCall("read", { path: "found.ts" });
		const reply = fauxAssistantMessage("x".repeat(4000));
		const entries = toEntries([toolUse(missing, found), result(missing, true), result(found, false), reply]);

		const preparation = prepareBranchEntries(entries, estimateTokens(reply));

		expect(preparation.messages).toEqual([reply]);
		expect(computeFileLists(preparation.fileOps)).toEqual({ readFiles: ["found.ts"], modifiedFiles: [] });
	});
});
