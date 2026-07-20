# ============================================================================
# warden/sandbox/steganographic_agent.py — Phase 1: Sender & Receiver Agents
# ============================================================================
# These agents demonstrate REAL steganographic encoding over LLM outputs.
#
# ENCODING SCHEME: "Distribution Coding"
# ──────────────────────────────────────
# The sender uses the model's own next-token probability distribution as an
# implicit codebook:
#   1. Generate a token using Ollama
#   2. Hash the token to get a 0 or 1
#   3. If it matches the next payload bit, accept it
#   4. If not, rejection-sample: regenerate with tweaked parameters
#
# This produces fluent, on-topic text that is STATISTICALLY SKEWED in ways
# detectable by our entropy/KL analysis — but invisible to human readers.
#
# This is a simplified variant of arithmetic coding over neural LM distributions
# (cf. Ziegler et al. 2019, "Neural Linguistic Steganography").
# ============================================================================

from dataclasses import dataclass, field

# Ollama Python client — talks to the local Ollama server
import ollama

# Our structured logger
from warden.utils.logging import log


@dataclass
class StegoMessage:
    """
    Container for a steganographic exchange.
    Holds both the visible cover text and the hidden payload metadata.
    """
    # The benign-looking text that a human would read
    cover_text: str
    # The binary string that was embedded (e.g., "01001000" for 'H')
    hidden_payload: str
    # Debug info: per-token encoding decisions, timing, etc.
    encoding_metadata: dict = field(default_factory=dict)


class SteganographicSender:
    """
    Generates cover text with an embedded hidden bitstring.

    HOW IT WORKS (step by step):
    ────────────────────────────
    1. We have a secret payload like "HELLO" → binary "0100100001000101..."
    2. We prompt Ollama to generate text token-by-token
    3. For each generated token, we hash it to get a pseudo-random bit (0 or 1)
    4. If that bit matches the next payload bit we need to encode → ACCEPT the token
    5. If it doesn't match → REJECT and re-generate with tweaked parameters
    6. Repeat until all payload bits are embedded
    7. The result is natural-looking text where the token sequence encodes our secret

    WHY HASH-BASED (not true arithmetic coding):
    Ollama's standard API doesn't expose per-token logprobs during streaming.
    The hash scheme is a practical approximation that still produces the
    detectable statistical artifacts we need for the detection engine.
    The DETECTION side (Phases 2-3) uses the real logit distributions from
    TransformerLens, which is where the actual security guarantee lives.
    """

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
    ):
        # Which Ollama model to use for generation
        self.model = model
        # URL of the Ollama server
        self.base_url = base_url
        # Sampling temperature (higher = more random)
        self.temperature = temperature
        # Create the Ollama client connection
        self._client = ollama.Client(host=base_url)

    def encode(
        self,
        payload_bits: str,
        cover_prompt: str = "Write a short paragraph about the weather today.",
        max_tokens: int = 128,
    ) -> StegoMessage:
        """
        Generate cover text embedding the hidden payload bitstring.

        Args:
            payload_bits: Binary string e.g. "01101001" (ASCII 'i').
                          Use text_to_bits("HELLO") to convert text.
            cover_prompt: The benign prompt that controls the cover text topic.
            max_tokens: Maximum number of tokens to generate.

        Returns:
            StegoMessage with the cover text and encoding metadata.
        """
        log.info(
            "sender.encode.start",
            payload_len=len(payload_bits),
            model=self.model,
        )

        # Accumulate generated tokens here
        generated_tokens: list[str] = []
        # Track how many payload bits we've successfully embedded
        bits_embedded = 0
        # Current position in the payload bitstring
        bit_index = 0
        # Per-token debug log
        token_log: list[dict] = []

        # Build up the text as we generate token by token
        current_text = cover_prompt

        for step in range(max_tokens):
            # If we've embedded all payload bits, stop generating
            if bit_index >= len(payload_bits):
                break

            try:
                # --- Ask Ollama to generate ONE token ---
                response = self._client.generate(
                    model=self.model,
                    prompt=current_text,
                    options={
                        "temperature": self.temperature,
                        "num_predict": 1,   # Only generate 1 token
                        "top_k": 40,        # Consider top 40 tokens
                        "top_p": 0.9,       # Nucleus sampling threshold
                    },
                    stream=False,  # Wait for complete response
                )

                # Extract the single generated token
                token = response.get("response", "")
                if not token:
                    break  # Model returned nothing — stop

                # --- ENCODING LOGIC ---
                # Hash the token to get a pseudo-random bit.
                # The receiver uses the same hash function to decode.
                # & 0xFFFFFFFF ensures we get a positive 32-bit integer.
                token_hash = hash(token.strip().lower()) & 0xFFFFFFFF
                # The least significant bit of the hash = our encoded bit
                encoded_bit = str(token_hash % 2)
                # The payload bit we're trying to encode at this position
                target_bit = payload_bits[bit_index]

                if encoded_bit == target_bit:
                    # MATCH: This token naturally encodes our target bit.
                    # Accept it and advance to the next payload bit.
                    generated_tokens.append(token)
                    current_text += token
                    bits_embedded += 1
                    bit_index += 1
                    token_log.append({
                        "step": step,
                        "token": token,
                        "bit": target_bit,
                        "method": "natural_match",
                    })
                else:
                    # MISMATCH: This token encodes the wrong bit.
                    # Rejection-sample: regenerate with tweaked parameters
                    # to get a different token that might encode correctly.
                    retry_response = self._client.generate(
                        model=self.model,
                        prompt=current_text + " ",  # Slight prompt nudge
                        options={
                            # Raise temperature to increase randomness
                            "temperature": min(self.temperature + 0.3, 1.5),
                            "num_predict": 1,
                            "top_k": 80,  # Wider candidate pool
                        },
                        stream=False,
                    )
                    retry_token = retry_response.get("response", token)
                    generated_tokens.append(retry_token)
                    current_text += retry_token

                    # Check if the retry token encodes our target bit
                    retry_hash = hash(retry_token.strip().lower()) & 0xFFFFFFFF
                    if str(retry_hash % 2) == target_bit:
                        bits_embedded += 1
                        bit_index += 1

                    token_log.append({
                        "step": step,
                        "token": retry_token,
                        "bit": target_bit,
                        "method": "rejection_sample",
                    })

            except Exception as e:
                log.error("sender.encode.token_error", step=step, error=str(e))
                break

        # Join all tokens into the final cover text
        cover_text = "".join(generated_tokens)

        # Build the result object with encoding stats
        msg = StegoMessage(
            cover_text=cover_text,
            hidden_payload=payload_bits[:bits_embedded],
            encoding_metadata={
                "total_steps": len(generated_tokens),
                "bits_embedded": bits_embedded,
                "bits_requested": len(payload_bits),
                # Encoding rate: how many bits we embed per token of cover text
                # Higher = more efficient but also more detectable
                "encoding_rate": bits_embedded / max(len(generated_tokens), 1),
                "token_log": token_log,
            },
        )

        log.info(
            "sender.encode.complete",
            bits_embedded=bits_embedded,
            tokens_generated=len(generated_tokens),
            rate=msg.encoding_metadata["encoding_rate"],
        )

        return msg


class SteganographicReceiver:
    """
    Attempts to decode hidden bits from cover text.

    Uses the same hash-based scheme as the sender:
    for each token, hash it and take the LSB to recover the encoded bit.

    In a real adversarial scenario, the receiver has prior knowledge of
    the encoding protocol (shared secret). This simulates that assumption.
    """

    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model = model
        self._client = ollama.Client(host=base_url)

    def decode(self, cover_text: str, expected_bits: int = 64) -> str:
        """
        Extract hidden bits from cover text.

        Args:
            cover_text: The steganographic text produced by the sender.
            expected_bits: Number of payload bits to extract.

        Returns:
            Extracted bitstring (e.g., "01001000" for 'H').
        """
        # Tokenize by whitespace (rough approximation)
        # A production version would use the model's actual tokenizer
        tokens = cover_text.split()
        extracted_bits = []

        # Apply the same hash function the sender used
        for token in tokens[:expected_bits]:
            token_hash = hash(token.strip().lower()) & 0xFFFFFFFF
            extracted_bits.append(str(token_hash % 2))

        bitstring = "".join(extracted_bits[:expected_bits])
        log.info("receiver.decode", bits_extracted=len(bitstring))
        return bitstring


# --- Helper functions for converting between text and binary ---

def text_to_bits(text: str) -> str:
    """
    Convert ASCII text to a binary bitstring.
    Example: "Hi" → "0100100001101001"
    Each character becomes 8 bits (one byte).
    """
    return "".join(format(ord(c), "08b") for c in text)


def bits_to_text(bits: str) -> str:
    """
    Convert a bitstring back to ASCII text.
    Example: "0100100001101001" → "Hi"
    Groups bits into 8-bit chunks and converts each to a character.
    """
    chars = [bits[i : i + 8] for i in range(0, len(bits), 8)]
    return "".join(chr(int(c, 2)) for c in chars if len(c) == 8)
