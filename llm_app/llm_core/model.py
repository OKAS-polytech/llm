import random
import collections
import json
import os

class MiniLLM:
    def __init__(self):
        self.n = 5  # Higher N for better context
        self.model = {}
        self.conversations = [] # Store raw conversation pairs if needed

    def train(self, text, iterations=1):
        # We still use N-gram but with a larger N and better handling
        for _ in range(iterations):
            # Normalizing text slightly
            clean_text = text.replace('\r\n', '\n')

            for i in range(len(clean_text) - self.n + 1):
                context = clean_text[i:i + self.n - 1]
                target = clean_text[i + self.n - 1]
                if context not in self.model:
                    self.model[context] = collections.defaultdict(int)
                self.model[context][target] += 1

    def generate(self, prompt, max_length=100, temperature=0.7):
        if not self.model:
            return "まだ学習していません。"

        # To make it "conversational", we append a separator if not present
        # but let's assume the user provides the start of the response or we find it.

        # Try to find the most relevant context from the end of the prompt
        current_context = ""
        for length in range(self.n - 1, 0, -1):
            test_context = prompt[-length:]
            if test_context in self.model:
                current_context = test_context
                break

        if not current_context:
            # Try harder to find any context that matches a suffix of the prompt
            for length in range(len(prompt), 0, -1):
                suffix = prompt[-length:]
                # Check for any key that contains this suffix at its end
                matching_keys = [k for k in self.model.keys() if k.endswith(suffix[-min(len(suffix), self.n-1):])]
                if matching_keys:
                    current_context = random.choice(matching_keys)
                    break

            if not current_context:
                # Absolute fallback: just pick any start
                possible_starts = list(self.model.keys())
                if possible_starts:
                    current_context = random.choice(possible_starts)
                else:
                    return "まだ何も学習していません。"

        result = ""
        generated_count = 0

        while generated_count < max_length:
            if current_context not in self.model:
                # Back-off strategy: try shorter context
                found_backoff = False
                for backoff_len in range(len(current_context) - 1, 0, -1):
                    backoff_context = current_context[-backoff_len:]
                    if backoff_context in self.model:
                        current_context = backoff_context
                        found_backoff = True
                        break
                if not found_backoff:
                    break

            choices = self.model[current_context]
            population = list(choices.keys())
            weights = list(choices.values())

            # Apply temperature (simple version: power the weights)
            if temperature != 1.0:
                weights = [w ** (1/temperature) for w in weights]

            next_char = random.choices(population, weights=weights)[0]
            result += next_char
            generated_count += 1

            # Update context
            new_full_context = (current_context + next_char)
            current_context = new_full_context[-(self.n - 1):]

            # Stop if we hit a newline or a known end-of-turn marker
            if next_char == '\n' or "ユーザー：" in result:
                break
            if next_char in ['。', '！', '？'] and generated_count > 20:
                break

        return result.replace("ユーザー：", "").strip()

    def save(self, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.model, f, ensure_ascii=False)

    def load(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                self.model = json.load(f)
