#pragma once
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace slopfab::music::ace {
inline std::string trim(const std::string& value) {
  auto start = value.find_first_not_of(" \n\r\t");
  if (start == std::string::npos)
    return {};
  return value.substr(start, value.find_last_not_of(" \n\r\t") + 1 - start);
}

struct Metadata {
  std::string bpm = "N/A", key = "N/A", meter = "N/A", language, caption;
};

// Read the flat fields emitted by Flash. Keep the original plan for the LM,
// replacing only duration so that the requested frame ceiling and plan agree.
inline std::string plan_text(const std::string& generated, double duration, Metadata& meta) {
  if (generated.find("</think>") == std::string::npos)
    throw std::runtime_error("ACE Music did not complete its metadata plan");
  std::ostringstream result;
  result << std::setprecision(15);
  bool wrote_duration = false, in_caption = false;
  std::string caption;
  std::istringstream input(generated);
  std::string line;
  while (std::getline(input, line)) {
    // Flash wraps long YAML scalars on indented continuation lines.
    if (in_caption && !line.empty() && (line.front() == ' ' || line.front() == '\t')) {
      result << line << "\n";
      if (!caption.empty())
        caption += ' ';
      caption += trim(line);
      continue;
    }
    in_caption = false;
    if (line == "</think>" && !wrote_duration)
      result << "duration: " << duration << "\n";
    if (line.rfind("duration:", 0) == 0) {
      result << "duration: " << duration << "\n";
      wrote_duration = true;
      continue;
    }
    result << line << "\n";
    auto colon = line.find(':');
    if (colon == std::string::npos)
      continue;
    auto key = line.substr(0, colon), value = trim(line.substr(colon + 1));
    if (key == "caption") {
      in_caption = true;
      if (value != ">" && value != "|" && value != ">-" && value != "|-")
        caption = value;
      continue;
    }
    if (value.size() >= 2 && (value.front() == '\'' || value.front() == '"') &&
        value.front() == value.back())
      value = value.substr(1, value.size() - 2);
    if (value.empty() || value == "null" || value == "N/A" || value == "none")
      continue;
    if (key == "bpm")
      meta.bpm = value;
    if (key == "keyscale")
      meta.key = value;
    if (key == "language")
      meta.language = trim(value.substr(0, value.find(',')));
    if (key == "timesignature")
      meta.meter = trim(value.substr(0, value.find("time signature")));
  }
  if (caption.size() >= 2 && (caption.front() == '\'' || caption.front() == '"') &&
      caption.front() == caption.back())
    caption = caption.substr(1, caption.size() - 2);
  if (!caption.empty() && caption != "N/A" && caption != "null" && caption != "none")
    meta.caption = caption;
  return trim(result.str());
}

} // namespace slopfab::music::ace
