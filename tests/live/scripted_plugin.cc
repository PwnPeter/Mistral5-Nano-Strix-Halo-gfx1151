// A NemoChonk plugin that replays answers from a file. test_bench.py uses it to run bench.py against the real server
// without a GPU: it tests the server and the client, not the model.
// SCRIPTED_ANSWERS names the file. Each line is "TRIGGER IDS : ANSWER IDS". The first trigger found in the prompt wins.
#include "engine/ffi/backend.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

namespace crucible::ffi {
namespace {
using Clock = std::chrono::steady_clock;

struct Slot {
  OpenRequest request;
  std::vector<int> answer;
  uint64_t generation = 0;
  size_t row = 0, sent = 0;
  int passes = 0, proposed = 0, accepted = 0;
  Clock::time_point opened = Clock::now(), first;
};

std::vector<int> Ids(const std::string& text) {
  std::istringstream in(text);
  return {std::istream_iterator<int>(in), {}};
}

std::vector<int> Answer(const std::vector<int>& prompt) {
  std::ifstream file(std::getenv("SCRIPTED_ANSWERS"));
  for (std::string line; std::getline(file, line);) {
    const auto colon = line.find(':');
    const auto trigger = Ids(line.substr(0, colon));
    if (trigger.empty() || !std::ranges::search(prompt, trigger).empty()) return Ids(line.substr(colon + 1));
  }
  throw Failure(CRUCIBLE_E_REFUSED, "no scripted answer for this prompt");
}

class Session final : public SessionBackend {
 public:
  // A lone prompt gets passes of 16,384 rows, as in the engine.
  Session(int slots, int context) : info_{slots, context, slots == 1 ? 16384 : 2048, 16384} {}
  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return false; }
  Events Open(uint64_t id, const OpenRequest& request) override {
    slots_[id] = {request, Answer(request.ids), ++generation_};
    return {Make(id, CRUCIBLE_EVENT_OPENED)};
  }
  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int, const PartCallback& part) override {
    auto& slot = slots_.at(id);
    const auto prompt = [](const Slot& s) { return SessionInfo::Prompt{s.request.ids.size(), 0, s.row}; };
    bool contended = !decoders.empty(), peer_waits = false;
    for (const auto& [other, s] : slots_) {
      if (other != id) (s.sent ? contended : peer_waits) |= s.sent || prompt(s).Waits();
    }
    const int rows = info_.PrefillChunkRows(contended, !decoders.empty(), prompt(slot), peer_waits);
    if (!decoders.empty()) part(VerifyStep(decoders));
    slot.row += rows;
    if (slot.row < slot.request.ids.size()) return {};
    slot.first = Clock::now();
    return Send(id, 1);
  }
  Events Step(const std::vector<uint64_t>& ids) override { return All(ids, 0); }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return All(ids, 5); }
  Events SpecStep(uint64_t id) override { return All({id}, 5); }
  void Settle() override {}
  void Close(uint64_t id) override { slots_.erase(id); }

 private:
  Event Make(uint64_t id, int kind) const {
    const auto& slot = slots_.at(id);
    Event e;
    e.kind = kind;
    e.request_id = id;
    e.slot_generation = slot.generation;
    e.slot_context = info_.context;
    e.has_draft = slot.request.spec != 0;
    e.draft_steps = slot.passes;
    e.draft_proposed = slot.proposed;
    e.draft_accepted = slot.accepted;
    return e;
  }
  // A pass drafts up to `depth` tokens, but none past the end of the reply. The target accepts two of them.
  Events All(const std::vector<uint64_t>& ids, int depth) {
    Events all;
    for (const auto id : ids) {
      auto& slot = slots_.at(id);
      const int proposed = std::min({depth, slot.request.spec, slot.request.max_tokens - int(slot.sent) - 1});
      const int accepted = std::min(2, proposed);
      slot.passes += proposed > 0;
      slot.proposed += proposed;
      slot.accepted += accepted;
      std::ranges::move(Send(id, 1 + accepted), std::back_inserter(all));
    }
    return all;
  }
  Events Send(uint64_t id, int tokens) {
    auto& slot = slots_.at(id);
    const auto& request = slot.request;
    Events out;
    bool stopped = false;
    while (tokens-- && !stopped && slot.sent < size_t(request.max_tokens)) {
      auto e = Make(id, CRUCIBLE_EVENT_TOKEN);
      e.token = slot.sent < slot.answer.size() ? slot.answer[slot.sent] : 2;
      for (int i = 0; i < request.top_logprobs; ++i) e.logprobs.push_back({e.token + i, -.125f * float(i + 1)});
      stopped = request.default_stop ? e.token == 2 : std::ranges::count(request.stop_ids, e.token) > 0;
      out.push_back(e);
      ++slot.sent;
    }
    if (!stopped && slot.sent < size_t(request.max_tokens)) return out;
    auto e = Make(id, CRUCIBLE_EVENT_DONE);
    e.stopped = stopped;
    e.prompt_tokens = request.ids.size();
    e.completion_tokens = slot.sent;
    e.prefill_seconds = std::chrono::duration<double>(slot.first - slot.opened).count();
    e.decode_seconds = std::chrono::duration<double>(Clock::now() - slot.first).count();
    if (request.constraint) e.constraint_counts.emplace();
    out.push_back(e);
    slots_.erase(id);
    return out;
  }

  SessionInfo info_;
  std::map<uint64_t, Slot> slots_;
  uint64_t generation_ = 0;
};

class Engine final : public EngineBackend {
 public:
  explicit Engine(const LoadConfig& load) : info_{262144, load.context, 16, 2, 72, 3072} { info_.has_vision = load.vision; }
  EngineInfo Info() const override { return info_; }
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<Session>(config.slots, info_.context);
  }
  void CopyLogits(int, int, float*) override { throw Failure(CRUCIBLE_E_REFUSED, "a script has no logits"); }
  int LogitRows() const override { return 0; }

 private:
  EngineInfo info_;
};
}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) { return std::make_unique<Engine>(config); }
}  // namespace crucible::ffi
