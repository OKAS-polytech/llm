import random
import collections
import json
import os

class MiniLLM:
    def __init__(self):
        self.n = 3  # Trigram by default
        self.model = {}

    def train(self, text, iterations=1):
        # Simplistic training: just populating n-gram frequency
        # For a "true" LLM feel with no external libs, we stick to n-grams or a tiny manual backprop RNN.
        # Given "ultra minimal", n-gram is most robust and explainable.

        for _ in range(iterations):
            for i in range(len(text) - self.n + 1):
                context = text[i:i + self.n - 1]
                target = text[i + self.n - 1]
                if context not in self.model:
                    self.model[context] = collections.defaultdict(int)
                self.model[context][target] += 1

    def generate(self, start_text, max_length=50):
        if not self.model:
            return "まだ学習していません。"

        if not start_text:
            start_text = random.choice(list(self.model.keys()))

        current_context = start_text[-(self.n - 1):]
        result = start_text

        for _ in range(max_length):
            if current_context not in self.model:
                break

            choices = self.model[current_context]
            # Weighted random choice
            population = list(choices.keys())
            weights = list(choices.values())

            next_char = random.choices(population, weights=weights)[0]
            result += next_char
            current_context = result[-(self.n - 1):]

            if next_char in ['。', '！', '？']:
                break

        return result

    def save(self, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.model, f, ensure_ascii=False)

    def load(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                self.model = json.load(f)
