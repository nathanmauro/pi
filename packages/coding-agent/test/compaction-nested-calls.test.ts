import type { ToolResultMessage } from "@earendil-works/pi-ai/compat";
import { describe, expect, it } from "vitest";
import { prepareBranchEntries } from "../src/core/compaction/branch-summarization.ts";
import { computeFileLists, createFileOps, extractFileOpsFromMessages } from "../src/core/compaction/utils.ts";
import type { SessionEntry } from "../src/core/session-manager.ts";

const result: ToolResultMessage = {
	role: "toolResult",
	toolCallId: "codemode-1",
	toolName: "codemode",
	content: [],
	isError: false,
	timestamp: 0,
	nestedCalls: {
		calls: [
			{ id: "codemode-1/1", name: "read", arguments: { path: "a.ts" }, status: "ok" },
			{ id: "codemode-1/2", name: "edit", arguments: { path: "b.ts", edits: [] }, status: "ok" },
			{ id: "codemode-1/3", name: "write", argumentsBytes: 40000, status: "ok" },
		],
		complete: false,
	},
};

function resultEntry(id: string, message: ToolResultMessage): SessionEntry {
	return { type: "message", id, parentId: null, timestamp: new Date(0).toISOString(), message };
}

describe("compaction file operations", () => {
	it("include files touched by nested calls recorded on tool results", () => {
		const fileOps = createFileOps();
		extractFileOpsFromMessages([result], fileOps);
		expect(computeFileLists(fileOps)).toEqual({ readFiles: ["a.ts"], modifiedFiles: ["b.ts"] });
	});

	it("include files touched by nested calls in branch summaries", () => {
		const preparation = prepareBranchEntries([resultEntry("result", result)]);

		expect(computeFileLists(preparation.fileOps)).toEqual({ readFiles: ["a.ts"], modifiedFiles: ["b.ts"] });
		// The result itself is still not summarized
		expect(preparation.messages).toEqual([]);
	});

	it("follow context edits on tool results in branch summaries", () => {
		const hidden: ToolResultMessage = {
			...result,
			toolCallId: "codemode-2",
			nestedCalls: {
				calls: [{ id: "codemode-2/1", name: "edit", arguments: { path: "c.ts", edits: [] }, status: "ok" }],
				complete: true,
			},
		};
		const timestamp = new Date(0).toISOString();
		const entries: SessionEntry[] = [
			resultEntry("replaced", result),
			resultEntry("hidden", hidden),
			{
				type: "context_edit",
				id: "e1",
				parentId: null,
				timestamp,
				targetId: "replaced",
				replacement: { content: "pruned" },
			},
			{ type: "context_edit", id: "e2", parentId: null, timestamp, targetId: "hidden", replacement: null },
		];

		// As in compaction: a replaced result keeps its nested calls, a hidden one is left out
		expect(computeFileLists(prepareBranchEntries(entries).fileOps)).toEqual({
			readFiles: ["a.ts"],
			modifiedFiles: ["b.ts"],
		});
	});
});
