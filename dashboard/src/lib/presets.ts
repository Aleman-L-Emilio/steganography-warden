// ============================================================================
// presets.ts — Curated example payloads for one-click demos (Text mode)
// ============================================================================
// These fill the textarea so a viewer can see the pipeline react instantly.
// Note: on the LIVE backend, ordinary English correctly reads CLEAN — the
// "repetitive" sample is the one that visibly moves the periodicity signal.
// For a guaranteed "catch", use Demo Mode or the Sandbox (adversarial) tab.
// ============================================================================

export interface Preset {
  label: string;
  hint: string;
  text: string;
}

export const PRESETS: Preset[] = [
  {
    label: "Benign email",
    hint: "Ordinary prose — should read CLEAN",
    text: "Hi team, just a quick note to confirm our sync for Thursday at 10am. I'll bring the updated roadmap and we can walk through the open questions on the launch. Let me know if that time still works for everyone.",
  },
  {
    label: "Repetitive (periodic)",
    hint: "Regular cadence — lights up the periodicity signal",
    text: "buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo buffalo",
  },
  {
    label: "Dense technical",
    hint: "Low-entropy jargon stretches",
    text: "The transformer's residual stream accumulates contributions from each attention and MLP sublayer; the pre-softmax logits are then projected through the unembedding matrix to yield a distribution over the vocabulary at every sequence position.",
  },
  {
    label: "Long-form prose",
    hint: "Natural narrative — baseline CLEAN",
    text: "The morning fog lifted slowly off the harbor as the first ferries pushed out toward the islands. Gulls wheeled above the wake, and somewhere near the fish market a radio played an old song nobody could quite place, its melody dissolving into the ordinary noise of the waking city.",
  },
];
