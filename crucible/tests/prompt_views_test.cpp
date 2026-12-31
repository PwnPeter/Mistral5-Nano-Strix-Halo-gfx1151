// SPDX-License-Identifier: Apache-2.0
// Host unit tests for per-request isolated PromptViews copy drafter (gufo #2664/#2696 MIT).
#include "../engine/runtime/prompt_views.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace crucible::prompt_views;

static ViewTokenizer ByteTokenizer() {
  // Byte-level synthetic tokenizer: token IDs 1000..1255 map 1:1 to raw bytes, <1000 are control tokens.
  return {
      [](std::uint32_t tok, std::string& out) -> bool {
        if (tok < 1000 || tok >= 1256) return false;
        out.push_back(static_cast<char>(tok - 1000));
        return true;
      },
      [](std::string_view text, std::vector<std::uint32_t>& ids) {
        for (unsigned char c : text) ids.push_back(1000u + c);
      },
  };
}

static std::vector<int> EncodeBytes(std::string_view s) {
  std::vector<int> out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(1000 + int(c));
  return out;
}

static std::string DecodeBytes(std::span<const int> ids) {
  std::string out;
  for (int id : ids) {
    if (id >= 1000 && id < 1256) out.push_back(static_cast<char>(id - 1000));
  }
  return out;
}

static void TestLineNumberAndViews() {
  assert(LineNumberLength("12| foo\n") == 3);
  assert(LineNumberLength("  42: bar\n") == 5);
  assert(LineNumberLength("7\tbaz\n") == 2);
  assert(LineNumberLength("100\xE2\x86\x92qux\n") == 6);
  assert(LineNumberLength("not a line\n") == 0);

  // Numbered CRLF run produces BOTH CRLF-preserving and LF-normalized bare & JSON views (#2696).
  const std::string src = "1| alpha\r\n2| beta\r\n3| gamma\r\n";
  const auto views = ViewsOf(src);
  assert(views.plain.size() == 2);
  assert(views.plain[0] == "alpha\r\nbeta\r\ngamma\r\n");
  assert(views.plain[1] == "alpha\nbeta\ngamma\n");
  assert(views.json.size() == 2);
  assert(views.json[0] == "alpha\\r\\nbeta\\r\\ngamma\\r\\n");
  assert(views.json[1] == "alpha\\nbeta\\ngamma\\n");
}

static void TestViewLookupAndPerRequestIsolation() {
  const std::string user_a_prompt =
      "File:\n"
      "10| int add(int a, int b) {\n"
      "11|   return a + b;\n"
      "12| }\n"
      "13| int sub(int a, int b) {\n"
      "14|   return a - b;\n"
      "15| }\n";
  const auto prompt_a = EncodeBytes(user_a_prompt);

  ViewLookup slot_a;
  slot_a.Build(prompt_a, ByteTokenizer());
  slot_a.WaitForTest();

  // Plain bare-code copy across stripped line numbers:
  const auto reply_plain = EncodeBytes("int add(int a, int b) {\n  return");
  const auto copy_plain = slot_a.Find(reply_plain, {}, 6, 0, 12, false);
  assert(copy_plain.match >= 6);
  assert(!copy_plain.json);
  assert(DecodeBytes(copy_plain.tokens).starts_with(" a + b;\n}"));

  // JSON-escaped edit tool-call copy:
  const auto reply_json = EncodeBytes("int add(int a, int b) {\\n  return");
  const auto copy_json = slot_a.Find(reply_json, {}, 6, 0, 12, true);
  assert(copy_json.match >= 6);
  assert(copy_json.json);
  assert(DecodeBytes(copy_json.tokens).starts_with(" a + b;\\n}"));

  // Strict per-request isolation: clearing / re-binding for User B MUST NOT leak User A's code!
  slot_a.Clear();
  const auto prompt_b = EncodeBytes("1| hello\n2| world\n3| goodbye\n");
  slot_a.Build(prompt_b, ByteTokenizer());
  slot_a.WaitForTest();
  const auto leaked = slot_a.Find(reply_plain, {}, 6, 0, 12, false);
  assert(leaked.match == 0 && leaked.tokens.empty());
}

static void TestTekkenJsonVocabParsing() {
  // Minimal synthetic tekken.json with 256 byte tokens + 1 merged multi-byte token ("return").
  std::string json = "{\"vocab\":[";
  static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  auto b64 = [&](std::string_view s) {
    std::string out;
    int val = 0, bits = -6;
    for (unsigned char c : s) {
      val = (val << 8) + c;
      bits += 8;
      while (bits >= 0) {
        out.push_back(kB64[(val >> bits) & 63]);
        bits -= 6;
      }
    }
    if (bits > -6) out.push_back(kB64[((val << 8) >> (bits + 8)) & 63]);
    while (out.size() % 4) out.push_back('=');
    return out;
  };
  for (int b = 0; b < 256; ++b) {
    if (b) json += ",";
    std::string one(1, char(b));
    json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64(one) + "\"}";
  }
  json += ",{\"rank\":256,\"token_bytes\":\"" + b64("return") + "\"}]}";
  auto vocab = TekkenViewVocab::ParseTekkenJson(json);
  assert(vocab != nullptr);
  std::vector<std::uint32_t> ids;
  vocab->EncodeText("return", ids);
  assert(ids.size() == 1 && ids[0] == TekkenViewVocab::kSpecials + 256);
  std::string dec;
  assert(vocab->AppendToken(ids[0], dec));
  assert(dec == "return");
}

int main() {
  TestLineNumberAndViews();
  TestViewLookupAndPerRequestIsolation();
  TestTekkenJsonVocabParsing();
  std::puts("prompt_views_test: PASS");
  return 0;
}
