#include "../src/sheetsage/internal.h"
#include <iostream>

using namespace slopfab::sheetsage;

int main() {
  // Eight beats at 100 BPM. A held C crosses the bar and chord change.
  constexpr int n = 120;
  Predictions p{{n, 5}, {n, 40}, {n, 4}, {n, 2}, {n, 128}, {n, 24}, {n, 745}};
  for (int r = 0; r < n; ++r) {
    p.bar[r][3] = p.bar[r][16 + 3 - (r + 7) / 15 % 4] = 12;
    // Give each peak a shoulder on the neighboring 40 ms frames.
    auto peak = [r](int period) {
      int distance = std::min(r % period, period - r % period);
      return distance == 0 ? 10.f : distance == 1 ? 3.f : -10.f;
    };
    p.binary[r][2] = peak(15);
    p.binary[r][3] = peak(60);
    p.offset[r][0] = -.5f;
    p.unit[r][1] = p.key[r][0] = p.chord[r][r < 60 ? 12 : 45] = 12;
    int pitch = r < 15 ? 0 : r < 75 ? 60 : r < 90 ? 66 : 65;
    p.line[r][pitch ? pitch - 20 : 0] = 15;
    p.line[r][125] = r == 15 || r == 75 || r == 90 || r == 105 ? 10.f : -10.f;
    p.line[r][126] = -.5f;
  }
  auto result = score(p);
  if (result.notes != 4 || result.bars != 2 || result.bpm != 100 ||
      result.abc != "X:1\nM:4/4\nL:1/16\nQ:1/4=100\nK:C\n"
                    "\"C\"z4 C12- | \"Am\"C4 ^F4 =F4 F4 |]\n") {
    std::cerr << "Unexpected score\n" << result.abc;
    return 1;
  }
  // An attack near EOF must still be represented after quantization.
  p.line[119][45] = 0;
  p.line[119][47] = 15;
  p.line[119][125] = 10;
  result = score(p);
  if (result.notes != 5 || result.abc.find("F3 G |]") == std::string::npos) {
    std::cerr << "Missing final note\n" << result.abc;
    return 1;
  }
  return 0;
}
