#include "drama3.h"
#include "slopfab/text/tokenizer.h"
#include <stdexcept>

namespace slopfab::drama3 {
std::string tagged(const std::string& text, int speaker) {
  auto start = text.find_first_not_of(" \t\n\r");
  if (start == std::string::npos)
    throw std::invalid_argument("Drama 3 needs non-empty text");
  for (auto i = text.find("<|"); i != std::string::npos; i = text.find("<|", i + 2)) {
    auto end = text.find("|>", i);
    if (text.compare(i, 10, "<|speaker:") || end == std::string::npos || end < i + 11 ||
        end > i + 12)
      throw std::invalid_argument("only <|speaker:0|> through <|speaker:15|> tags are allowed");
    auto digits = text.substr(i + 10, end - i - 10);
    if (digits.find_first_not_of("0123456789") != std::string::npos ||
        (digits.size() == 2 && (digits[0] != '1' || digits[1] > '5')))
      throw std::invalid_argument("speaker index must be 0 to 15");
  }
  if (text.compare(start, 10, "<|speaker:") == 0)
    return text.substr(start);
  return "<|speaker:" + std::to_string(speaker) + "|> " + text;
}

std::vector<Row> prompt(const Options& o, const std::string& text,
                        const std::vector<Reference>& refs, bool dry) {
  text::Tokenizer tok;
  tok.load(o.tokenizer);
  if (tok.token_to_id("<|semantic:0|>") != first_code || tok.token_to_id("<|im_end|>") != 248046 ||
      tok.token_to_id("<|voice|>") != 248081)
    throw std::invalid_argument("expected Fish Audio Drama 3 tokenizer.json");
  std::vector<Row> rows;
  // Tokenize separate turns independently so BPE cannot merge across seams.
  auto add = [&](const std::string& segment) {
    for (int id : tok.encode(segment)) {
      if (id < 0 || id >= 252288)
        throw std::invalid_argument("Drama 3 token out of range");
      rows.push_back({id});
    }
  };
  add("<|im_start|>system\n");
  add(refs.empty() ? "convert the provided text to speech"
                   : "convert the provided text to speech reference to the following:");
  for (size_t i = 0; i < refs.size(); ++i) {
    add("\n\n[Reference " + std::to_string(i + 1) +
        "]\nText: " + tagged(refs[i].transcript, int(i)) + "\nSpeech: ");
    if (dry)
      rows.resize(rows.size() + (refs[i].pcm.size() + hop - 1) / hop);
    else {
      o.progress("reference", int(i), int(refs.size()));
      std::vector<Codes> frames;
#if SLOPFAB_WITH_VULKAN
      if (o.vulkan)
        frames = encode_vulkan(o, refs[i].pcm);
#endif
#if SLOPFAB_WITH_CUDA
      if (!o.vulkan)
        frames = encode(o, refs[i].pcm);
#endif
      if (frames.empty())
        throw std::runtime_error("Drama 3 reference encoder unavailable");
      for (auto codes : frames)
        rows.push_back({first_code + codes[0], codes});
    }
  }
  add("<|im_end|>\n");
  add("<|im_start|>user\n");
  add(tagged(text));
  add("<|im_end|>\n");
  add("<|im_start|>assistant\n<|voice|>");
  if (rows.size() > 8192)
    throw std::invalid_argument("Drama 3 prompt exceeds 8192 rows, shorten the text or references");
  return rows;
}
} // namespace slopfab::drama3
