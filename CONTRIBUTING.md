# Keeping a public lab notebook

Keep one current branch, main. Work on a short branch and propose a focused change. Use the commit hash to identify the code behind a result. Preserve a failed result when a later experiment succeeds. Append a dated correction for a bad comparison.

## A useful experiment entry

1. Write the question in one plain sentence. Say what someone would notice.
2. Give the device, software versions, precision, shape, input selection, seed, baseline and changed code.
3. Report first use, warm calls, synchronization, memory, setup, waiting, retries and full-task cost separately. State the number of pairs and the order.
4. Compare outputs. Include gradients and resumed optimizer state for training. For images keep one literal crop, state how it was selected and label any amplification.
5. Say what failed, which tests stopped early, what remains uncertain and what would reverse the decision.

Run the relevant commands in README.md. Explain skips. Keep identifiers, private data, tokens, weights and third-party trees out of patches. Confirm that you can distribute contributions under the repository license. Hub updates are deliberate publications. A merge into main has no publishing side effect.
