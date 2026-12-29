"""Distill project test selection and score held-out calls. No test target is executed."""
import argparse
import json
from pathlib import Path

from coding import matches, rows, tool, validate


# Six examples per target followed by three independent requests.
CHECKS = {
    "check-gemma4-cuda": [
        "I changed g4mma.c. Which test covers that?",
        "Test the 31B decoder after a change to the rotary kernel.",
        "I modified the tied Q6_K output projection in the 31B worker.",
        "We touched g4pack.c in the GPU kernels. Select a test.",
        "What should I run after editing g4attend.c?",
        "Test the 31B model after changing its sliding window attention.",
        "I changed g4rope.c. Pick one check.",
        "Verify rotary embeddings for the 31B decoder.",
        "Check the Q4_K Tensor Core projection in g4mma.c.",
    ],
    "check-linear-cuda": [
        "The Qwen3 NVFP4 matrix multiply implementation changed.",
        "I adjusted the gradients in rowgrad.c.",
        "Select a test for batched BF16 vocabulary argmax in Qwen3.",
        "Please test the joined QKV projection in Qwen3.",
        "Run a focused check after changes in nvfp4.c.",
        "The generic matrix runner now accepts strided BF16 weights.",
        "Which target exercises a change to nvmma.c?",
        "Pick the test for the Qwen3 transpose gradient.",
        "Verify packed FP4 projection tiles in the generic linear backend.",
    ],
    "check-flash-cuda": [
        "I touched froute.c. Select a test.",
        "Test expert routing in the GLM-4.7 worker.",
        "We modified the latent attention kernel in fmlapair.c.",
        "What should I run after editing fdelta.c?",
        "Verify the native GLM mixture of experts on the GPU.",
        "Check the four-row recurrent state update after a change to fconv.c.",
        "Which target covers fproject.c?",
        "Pick the GPU test for GLM expert dispatch.",
        "I changed the recurrence in fdelta.c and want a focused test.",
    ],
}
SYSTEM = "Use run_check exactly once to pick the most relevant CUDA test. Do not write an explanation."
TOOL = tool("run_check", "Select one Makefile check to run.", target=dict(type="string", enum=list(CHECKS)))


def cases(held):
    for i in range(6, 9) if held else range(6):
        for target, phrases in CHECKS.items():
            messages = [dict(role="system", content=SYSTEM), dict(role="user", content=phrases[i])]
            yield dict(messages=messages, tools=[TOOL]), dict(name="run_check", arguments=dict(target=target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompts", action="store_true", help="print 18 training requests for cfllm distill")
    mode.add_argument("--validate", type=Path, help="check the 18 teacher labels before training")
    mode.add_argument("--reference", action="store_true", help="print 9 hand-labeled cases for tune --eval")
    mode.add_argument("--held", action="store_true", help="print the 9 requests for --chat-stream")
    mode.add_argument("--score", type=Path, help="score 9 --chat-stream replies in order")
    args = parser.parse_args()
    if args.validate:
        validate(args.validate, list(cases(False)))
    elif args.score:
        answers = list(rows(args.score))
        tests = list(cases(True))
        if len(answers) != len(tests):
            raise ValueError(f"expected {len(tests)} replies, got {len(answers)}")
        hits = 0
        for (prompt, expected), reply in zip(tests, answers):
            if matches(reply, expected):
                hits += 1
            else:
                print(prompt["messages"][-1]["content"], "expected", expected["arguments"], "got", reply)
        print(f"{hits}/{len(tests)} correct calls")
    else:
        for prompt, expected in cases(not args.prompts):
            if args.reference:
                call = dict(id="call_1", type="function", function=expected)
                prompt["messages"].append(dict(role="assistant", content="", tool_calls=[call]))
                prompt["stop_at_eos"] = True
            print(json.dumps(prompt))


if __name__ == "__main__":
    main()
