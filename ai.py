from collections import Counter, defaultdict
import difflib
import gzip
import hashlib
import json
import math
import os
import random
import re

# ==========================================================
# SETTINGS (Edit any of these to tune your AI's behavior!)
# ==========================================================

# --- TRAINING SETTINGS (Requires /reset + retrain if changed) ---
CONTEXT_SIZE = 3  # Grammar memory: how many previous words to look at (2, 3, 4)
SEMANTIC_WINDOW = 10  # Meaning range: how many nearby words teach word meaning

# --- GENERATION SETTINGS (Instant! No retrain needed) ---
TOPIC_BOOST = 3.0  # How strongly scene topic steers word choice (0.0 = off, 5.0 = strong)
CREATIVITY = 0.75  # Temperature: 0.5 = safer/focused, 1.0 = normal, 1.5 = wilder
MIN_CHOICES = 2  # Anti-copying: require at least N choices for 3+ word chains (1 = allow exact quotes)
MAX_WORDS = 50  # Max words per generated sentence
MIN_WORDS_BEFORE_STOP = 6  # Min new words before stopping at . ! ?
TOPIC_MEMORY = 25  # How many recent words define the active scene topic

# --- FILE SETTINGS ---
MEMORY_FILE = "brain.json.gz"  # Changing this creates/loads a separate brain file
# ==========================================================


class SemanticPredictor:

  def __init__(
      self,
      context_size=CONTEXT_SIZE,
      semantic_window=SEMANTIC_WINDOW,
      memory_file=MEMORY_FILE,
  ):
    self.context_size = context_size
    self.semantic_window = semantic_window
    self.memory_file = memory_file

    # Grammar layer: {context_tuple: Counter({next_word: count})}
    self.model = defaultdict(Counter)
    # Meaning layer: {lowercase_word: Counter({neighbor_word: co_occurrence_weight})}
    self.meaning = defaultdict(Counter)
    self.word_freq = Counter()
    self.total_words = 0

    self.vocab = set()
    self.read_files = set()
    self.last_generated = ""
    self.unsaved_changes = False
    self._load_memory()

  def _tokenize(self, text):
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    return re.findall(r"\b\w+(?:['-]\w+)*\b|[.,!?;\"-]", text)

  def _is_content_word(self, word):
    """Learns automatically from word frequencies—no hardcoded word list."""
    w = word.lower()
    if len(w) <= 2 or not w.isalpha():
      return False
    if self.total_words > 1000 and (self.word_freq[w] / self.total_words) > 0.002:
      return False
    return True

  def _file_hash(self, filepath):
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
      for chunk in iter(lambda: f.read(65536), b""):
        hasher.update(chunk)
    return hasher.hexdigest()

  def _save_memory(self):
    pruned_meaning = {}
    for word, vec in self.meaning.items():
      if self._is_content_word(word):
        filtered = {
            k: v for k, v in vec.items() if self._is_content_word(k)
        }
        top_neighbors = dict(Counter(filtered).most_common(40))
        if top_neighbors:
          pruned_meaning[word] = top_neighbors

    serializable = {
        "read_files": list(self.read_files),
        "total_words": self.total_words,
        "word_freq": dict(self.word_freq),
        "meaning": pruned_meaning,
        "patterns": {"|||".join(k): dict(v) for k, v in self.model.items()},
    }
    with gzip.open(self.memory_file, "wt", encoding="utf-8") as f:
      json.dump(serializable, f, separators=(",", ":"))
    self.unsaved_changes = False

  def _load_memory(self):
    if os.path.exists(self.memory_file):
      with gzip.open(self.memory_file, "rt", encoding="utf-8") as f:
        data = json.load(f)
        self.read_files = set(data.get("read_files", []))
        self.total_words = data.get("total_words", 0)
        self.word_freq = Counter(data.get("word_freq", {}))
        for w, vec in data.get("meaning", {}).items():
          self.meaning[w] = Counter(vec)
        for k, v in data.get("patterns", {}).items():
          key_tuple = tuple(k.split("|||"))
          self.model[key_tuple] = Counter(v)
          if len(key_tuple) == 1:
            self.vocab.add(key_tuple[0])
  def reset_memory(self):
    self.model.clear()
    self.meaning.clear()
    self.word_freq.clear()
    self.total_words = 0
    self.vocab.clear()
    self.read_files.clear()
    self.last_generated = ""
    self.unsaved_changes = False
    if os.path.exists(self.memory_file):
      os.remove(self.memory_file)

  def _closest_word(self, word):
    matches = difflib.get_close_matches(
        word.lower(), self.vocab, n=1, cutoff=0.75
    )
    return matches[0] if matches else None

  def _cosine_similarity(self, vec1, vec2):
    if not vec1 or not vec2:
      return 0.0
    common = set(vec1.keys()) & set(vec2.keys())
    if not common:
      return 0.0
    dot = sum(vec1[k] * vec2[k] for k in common)
    norm1 = math.sqrt(sum(v * v for v in vec1.values()))
    norm2 = math.sqrt(sum(v * v for v in vec2.values()))
    if norm1 == 0 or norm2 == 0:
      return 0.0
    return dot / (norm1 * norm2)

  def get_similar_words(self, word, top_k=8):
    target = word.lower()
    if target not in self.meaning:
      fixed = self._closest_word(target)
      if fixed and fixed in self.meaning:
        target = fixed
      else:
        return None, []

    target_vec = self.meaning[target]
    scores = []
    for other_word, other_vec in self.meaning.items():
      if (
          other_word == target
          or self.word_freq[other_word] < 3
          or not self._is_content_word(other_word)
      ):
        continue
      sim = self._cosine_similarity(target_vec, other_vec)
      if sim > 0.05:
        scores.append((other_word, sim))

    scores.sort(key=lambda x: x[1], reverse=True)
    top_clues = [
        w for w, _ in target_vec.most_common(15) if self._is_content_word(w)
    ][:6]
    return target, (scores[:top_k], top_clues)

  def learn(self, text, save=False):
    """Learns grammar n-grams and context-clue meaning vectors purely from input text."""
    words = self._tokenize(text)
    if len(words) < 2:
      return

    lower_words = [w.lower() for w in words]

    for w in lower_words:
      if w.isalpha():
        self.word_freq[w] += 1
        self.total_words += 1

    for size in range(1, self.context_size + 1):
      for i in range(len(words) - size):
        context = tuple(lower_words[i : i + size])
        next_word = words[i + size]
        self.model[context][next_word] += 1
        if size == 1:
          self.vocab.add(context[0])

    content_indices = [
        i for i, w in enumerate(lower_words) if self._is_content_word(w)
    ]
    max_dist = self.semantic_window * 2 + 2
    for pos_idx, word_idx in enumerate(content_indices):
      center = lower_words[word_idx]

      for offset in range(-self.semantic_window, self.semantic_window + 1):
        if offset == 0:
          continue
        neighbor_pos = pos_idx + offset
        if 0 <= neighbor_pos < len(content_indices):
          neighbor_idx = content_indices[neighbor_pos]
          dist = abs(word_idx - neighbor_idx)
          if dist <= max_dist:
            neighbor = lower_words[neighbor_idx]
            weight = round(1.0 / dist, 3)
            self.meaning[center][neighbor] += weight

    self.unsaved_changes = True
    if save:
      self._save_memory()

  def learn_file(self, filepath, save=True):
    file_id = self._file_hash(filepath)
    if file_id in self.read_files:
      return False

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
      text = f.read()

    start_match = re.search(
        r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        re.IGNORECASE,
    )
    end_match = re.search(
        r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        re.IGNORECASE,
    )
    if start_match:
      text = text[start_match.end() :]
    if end_match:
      text = text[: end_match.start()]

    self.learn(text, save=False)
    self.read_files.add(file_id)

    if save:
      self._save_memory()
    return True

  def learn_folder(self, folderpath):
    txt_files = []
    for root, _, files in os.walk(folderpath):
      for file in files:
        if file.lower().endswith(".txt"):
          txt_files.append(os.path.join(root, file))

    if not txt_files:
      return 0, 0

    new_count = 0
    skipped_count = 0

    for idx, filepath in enumerate(txt_files, start=1):
      name = os.path.basename(filepath)
      if self.learn_file(filepath, save=False):
        new_count += 1
        print(f"  [{idx}/{len(txt_files)}] Learned: {name}")
      else:
        skipped_count += 1
        print(f"  [{idx}/{len(txt_files)}] Skipped (already read): {name}")

    if new_count > 0:
      print("Saving compressed semantic brain to disk...")
      self._save_memory()

    return new_count, skipped_count
  def _format_output(self, words):
    output = " ".join(words)
    output = re.sub(r"\s+([.,!?;])", r"\1", output)
    output = re.sub(r"\s*-\s*", "-", output)
    output = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', output)
    return output

  def _build_topic_vector(self, words):
    topic_vec = Counter()
    recent_content = [
        w.lower() for w in words[-TOPIC_MEMORY:] if self._is_content_word(w)
    ][-8:]
    for w in recent_content:
      if w in self.meaning:
        for neighbor, weight in self.meaning[w].items():
          topic_vec[neighbor] += weight
    return topic_vec

  def _pick_context_aware_word(self, word_counts, recent_words):
    candidates = list(word_counts.keys())
    base_weights = list(word_counts.values())

    if len(candidates) == 1:
      return candidates[0]

    topic_vec = self._build_topic_vector(recent_words)
    temp = max(0.1, CREATIVITY)
    adjusted_weights = []

    for cand, count in zip(candidates, base_weights):
      weight = float(count)
      if topic_vec and TOPIC_BOOST > 0:
        cand_lower = cand.lower()
        if cand_lower in self.meaning:
          sim = self._cosine_similarity(self.meaning[cand_lower], topic_vec)
          weight *= 1.0 + (sim * TOPIC_BOOST)
      adjusted_weights.append(weight ** (1.0 / temp))

    return random.choices(candidates, weights=adjusted_weights, k=1)[0]

  def generate(self, start_text, max_words=MAX_WORDS):
    words = self._tokenize(start_text)
    if not words:
      return ""

    if words[-1].lower() not in self.vocab:
      fixed = self._closest_word(words[-1])
      if fixed:
        words[-1] = fixed

    for i in range(max_words):
      word_counts = None
      for size in range(min(self.context_size, len(words)), 0, -1):
        context = tuple(w.lower() for w in words[-size:])
        if context in self.model:
          counts = self.model[context]
          if size <= 2 or len(counts) >= MIN_CHOICES:
            word_counts = counts
            break

      if not word_counts:
        break

      next_word = self._pick_context_aware_word(word_counts, words)
      words.append(next_word)

      if (i + 1) >= MIN_WORDS_BEFORE_STOP and next_word in {".", "!", "?"}:
        break

    result = self._format_output(words)
    self.last_generated = result
    return result

  def continue_story(self, max_words=MAX_WORDS):
    if not self.last_generated:
      return ""

    prev_words = self._tokenize(self.last_generated)
    if not prev_words:
      return ""

    history = list(prev_words[-TOPIC_MEMORY:])
    start_len = len(history)

    for i in range(max_words):
      word_counts = None
      for size in range(min(self.context_size, len(history)), 0, -1):
        context = tuple(w.lower() for w in history[-size:])
        if context in self.model:
          counts = self.model[context]
          if size <= 2 or len(counts) >= MIN_CHOICES:
            word_counts = counts
            break

      if not word_counts:
        break

      next_word = self._pick_context_aware_word(word_counts, history)
      history.append(next_word)

      if (i + 1) >= MIN_WORDS_BEFORE_STOP and next_word in {".", "!", "?"}:
        break

    new_words = history[start_len:]
    if not new_words:
      return ""

    new_sentence = self._format_output(new_words)
    self.last_generated = f"{self.last_generated} {new_sentence}"
    return new_sentence

  def respond_to_prompt(self, prompt_text, max_words=MAX_WORDS):
    """Finds a real sentence opener whose meaning matches your prompt topic."""
    prompt_words = self._tokenize(prompt_text)
    if not prompt_words:
      return ""

    meta_words = {
        "make",
        "write",
        "tell",
        "give",
        "create",
        "story",
        "about",
        "please",
    }
    content_prompt = [
        w.lower()
        for w in prompt_words
        if self._is_content_word(w) and w.lower() not in meta_words
    ]
    if not content_prompt:
      content_prompt = [
          w.lower() for w in prompt_words if self._is_content_word(w)
      ]

    topic_vec = Counter()
    for w in content_prompt:
      if w in self.meaning:
        topic_vec[w] += 5.0
        for neighbor, weight in self.meaning[w].items():
          topic_vec[neighbor] += weight

    sentence_starters = self.model.get((".",), {})
    if sentence_starters:
      starter_word = self._pick_context_aware_word(
          sentence_starters, content_prompt
      )
      words = [starter_word]
    elif content_prompt:
      words = [content_prompt[0].capitalize()]
    else:
      return self.generate(prompt_text, max_words=max_words)

    steering_history = content_prompt + words

    for i in range(max_words):
      word_counts = None
      for size in range(min(self.context_size, len(words)), 0, -1):
        context = tuple(w.lower() for w in words[-size:])
        if context in self.model:
          counts = self.model[context]
          if size <= 2 or len(counts) >= MIN_CHOICES:
            word_counts = counts
            break

      if not word_counts:
        break

      next_word = self._pick_context_aware_word(word_counts, steering_history)
      words.append(next_word)
      steering_history.append(next_word)

      if (i + 1) >= MIN_WORDS_BEFORE_STOP and next_word in {".", "!", "?"}:
        break

    result = self._format_output(words)
    self.last_generated = result
    return result


def main():
  bot = SemanticPredictor()

  print(
      f"=== Semantic Predictor (Context: {CONTEXT_SIZE} | Creativity:"
      f" {CREATIVITY}) ==="
  )
  print(
      f"Loaded {len(bot.model)} patterns & {len(bot.meaning)} word meanings"
      f" across {len(bot.read_files)} books."
  )
  print("Commands:")
  print("  /file <path.txt>   -> Train on a single text file (skips duplicates)")
  print("  /folder <path>     -> Train on all new .txt files in a folder")
  print("  /meaning <word>    -> Inspect learned meaning & context clues")
  print("  /prompt <topic>    -> Ask a topic/question & generate a themed reply")
  print("  /gen <start>       -> Generate a sentence from exact starting words")
  print("  /cont              -> Continue story using recent context clues")
  print("  /save              -> Save brain to disk now")
  print("  /reset             -> Wipe memory completely")
  print("  /quit              -> Save & exit\n")

  try:
    while True:
      user_input = input("You: ").strip()
      if not user_input:
        continue

      if user_input.lower() == "/quit":
        break
      elif user_input.lower() == "/save":
        bot._save_memory()
        print("Brain saved to disk.\n")
      elif user_input.lower() == "/reset":
        bot.reset_memory()
        print("Memory wiped.\n")
      elif user_input.startswith("/meaning "):
        query = user_input[9:].strip()
        resolved, data = bot.get_similar_words(query)
        if not resolved:
          print(f"No learned context clues for '{query}' yet.\n")
        else:
          similar, clues = data
          sim_str = ", ".join(f"{w} ({score:.2f})" for w, score in similar)
          print(f"Word: '{resolved}'")
          print(f"  Top context clues : {', '.join(clues)}")
          print(
              f"  Similar meanings  : {sim_str if sim_str else '(Need more data)'}\n"
          )
      elif user_input.startswith("/file "):
        path = user_input[6:].strip().strip('"')
        if os.path.isfile(path):
          print("Checking file...")
          if bot.learn_file(path, save=True):
            size_mb = os.path.getsize(bot.memory_file) / (1024 * 1024)
            print(
                f"(Done! Patterns: {len(bot.model)} | Meanings:"
                f" {len(bot.meaning)} | Size: {size_mb:.2f} MB)\n"
            )
          else:
            print("(Skipped! This exact file was already learned.)\n")
        else:
          print("File not found.\n")
      elif user_input.startswith("/folder "):
        folder = user_input[8:].strip().strip('"')
        if os.path.isdir(folder):
          print(f"Scanning '{folder}' for .txt files...")
          learned, skipped = bot.learn_folder(folder)
          if learned == 0 and skipped == 0:
            print("No .txt files found in that folder.\n")
          else:
            size_mb = (
                os.path.getsize(bot.memory_file) / (1024 * 1024)
                if os.path.exists(bot.memory_file)
                else 0
            )
            print(
                f"(Done! Learned: {learned} new | Skipped: {skipped} duplicates"
                f" | Patterns: {len(bot.model)} | Meanings:"
                f" {len(bot.meaning)} | Size: {size_mb:.2f} MB)\n"
            )
        else:
          print("Folder not found.\n")
      elif user_input.startswith("/prompt "):
        query = user_input[8:].strip()
        result = bot.respond_to_prompt(query)
        print(
            f"Response: {result if result else '(Not enough data yet)'}\n"
        )
      elif user_input.startswith("/gen "):
        prompt = user_input[5:].strip()
        result = bot.generate(prompt)
        print(
            f"Generated: {result if result else '(Not enough data yet)'}\n"
        )
      elif user_input.lower() in {"/cont", "/continue"}:
        result = bot.continue_story()
        print(
            f"Continued: {result if result else '(Use /gen or /prompt first!)'}\n"
        )
      else:
        print(
            "Unknown command. Use /folder <path> to train on books, /prompt"
            " <topic>, or /gen <start>.\n"
        )
  finally:
    if bot.unsaved_changes:
      print("Saving updates to disk...")
      bot._save_memory()


if __name__ == "__main__":
  main()
