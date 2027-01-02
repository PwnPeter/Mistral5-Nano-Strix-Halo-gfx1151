// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../model/nemochonk/model.h"
#include "../model/nemochonk/schema.h"
#include "../runtime/constraint.h"
#include "../runtime/sampling_penalty.h"
#include <bit>

namespace crucible::nemochonk {
// Request-local history, reset on Open together with the telemetry. A miss costs
// two credits. A useful second token earns two. A single accepted token holds
// depth two, recovers from depth one and cools a three-token chain.
struct SpecStats {
  SpecStats() = default;
  int probes=0, hits=0, proposed=0, accepted=0;
  std::array<int,dflash::kBlockRows> widths{};
  int credit=0;
  // A short binary window responds to phase changes without giving a
  // single lucky draft a second row. Cold lanes probe every fourth turn.
  struct Recent {
    float accepted=kDraftRateStart, first=kDraftRateStart;
    unsigned bits=0;
    int seen=0, donated=0;
    int Rate() const {
      return seen<5 || donated>=3 ? 50 : 100*std::popcount(bits)/seen;
    }
    void Observe(int count,int kept) {
      if (count==1) {
        // A probe that failed the lead gate still used its opportunity.
        donated=wave9::lead && donated>=3 ? 0 : donated+1;
        return;
      }
      donated=0;
      accepted=UpdateDraftRate(accepted,count-1,kept-1);
      first=UpdateDraftRate(first,1,int(kept>1));
      for (int j=1;j<count;++j) {
        bits=((bits<<1) | unsigned(j<kept)) & 1023u;
        seen=std::min(seen+1,10);
      }
    }
  };
  std::array<std::array<Recent,2>,2> tail{};  // [active - 2][thinking]
  Recent c4[2]{};  // Separate thinking from answer generation.

  void Plan(DecodeRow& row, int active, int capacity, bool enabled) const {
    if (BudgetC4(active,capacity,enabled)) {
      if (row.lookup.size()>1) row.lookup=row.lookup.first(1);
      if (row.lookup.empty() && row.depth>0) {
        const auto& phase=c4[row.thinking];
        row.c4_rate=phase.Rate();
        if constexpr (wave9::lead) {
          row.c4_ema=phase.accepted;
          if (wave11::slot_bar && phase.seen>=5 && !phase.donated) row.first_ema=phase.first;
          if (row.c4_rate<35) row.depth=0;
          else if (phase.donated>=3) row.depth=1;
        } else row.depth=std::min(row.depth,wave8::redistribute && row.c4_rate>=80 ? 2 : 1);
        row.adaptive=true;
        row.budgeted=true;
      }
      return;
    }
    if (!enabled || capacity!=16 || active<2 || active>4 || !row.mtp || !row.lookup.empty() || row.depth<=0) return;
    row.adaptive=true;
    if (wave11::slot_bar && active<=3) {
      row.tail_batch=active;
      row.tail_ema=tail[active-2][row.thinking].accepted;
    }
    const int depth=credit>=3 ? 3 : credit<=-3 ? 1 : 2;
    row.depth=std::min(row.depth,depth);
  }

  void Record(const DecodeRow& row,int count,int kept,int matches,bool report,int copied_len=-1,int copied_acc=-1) {
    // kept includes the mandatory root. A stop or a phase transition can
    // terminate a chain early. No rejected row contributes credit.
    if (row.budgeted) c4[row.thinking].Observe(count,kept);
    if (row.adaptive && !row.budgeted && count>1) {
      if (row.tail_batch==2 || row.tail_batch==3)
        tail[row.tail_batch-2][row.thinking].Observe(count,kept);
      const int delta=kept==1 ? -2 : kept>=3 ? 2 : count==2 ? 1 : count==4 ? -1 : 0;
      credit=std::clamp(credit+delta,-5,5);
    }
    if (!report) return;
    ++widths.at(count-1);
    const int eff_len = copied_len >= 0 ? copied_len : int(row.lookup.size());
    const int eff_acc = copied_len >= 0 ? (copied_acc >= 0 ? copied_acc : std::min(matches, eff_len)) : matches;
    if (eff_len > 0) {
      ++hits;
      proposed+=eff_len;
      accepted+=eff_acc;
    }
  }
};

// DRY is evaluated after verification, as each accepted token enters the history.
// Use the same keyed race for the drafter even when the guard is armed.
inline Race TargetRace(const sampling::Options& o, bool grammar, bool logprobs) {
  Race race{};
  if (!grammar && o.temperature>0 && o.top_k==0 && o.top_p==1 && o.min_p>0 && !o.BasePenalized())
    race={o.temperature,o.temperature*(std::log(o.min_p)-1e-6),o.seed};
  // Top-k needs its k best tokens, or a small bound on the ones it misses. Without top-k, the nucleus also depends on the
  // mass of the whole vocabulary: exact scores down to 3e-7 of the best weight leave little of it to the bounds.
  // Pure large top-k (k > 4 with top_p == 1 and min_p == 0) usually leaves fewer than k tokens within margin on confident
  // draws, paying both the screen and a full readout fallback; keep it on the direct readout path.
  const bool wide_ok = o.top_p<1 || (o.top_k>0 && (o.top_k<=4 || o.min_p>0));
  if (wave18::screen_bound_topp && !grammar && o.temperature>0 && wide_ok && !o.BasePenalized()) {
    race={o.temperature,std::max((o.top_k>0 ? -11.5 : -15.0)*o.temperature,kWideMargin),o.seed};
    race.wide=true;
    race.tail=o.top_k==0 && o.temperature>=1e-3;  // The device has 1/temperature in FP32.
  }
  race.screen=!logprobs && ((!o.temperature && !o.BasePenalized() && !(grammar && o.DryActive()))
                            || race.temperature>0);
  return race;
}

// The top-k or top-p draw from the listed tokens, or none if the tokens that are not listed could change it. Each of those
// has a weight below exp(margin / temperature) of the best one. `seen` holds penalized logits. No penalty raises a logit,
// so a listed token that fell below the margin counts as one that is not listed.
inline std::optional<int> WideDraw(std::vector<sampling::Candidate> seen, double peak, unsigned long long tail,
                                   const Race& race, const sampling::Options& o, uint64_t position) {
  constexpr double kSlack=1e-9;  // More than the rounding of a sum of kVocab weights in any order.
  const size_t listed=seen.size(), limit=o.top_k>0 ? o.top_k : kVocab;
  std::erase_if(seen,[&](const auto& c) { return c.value-peak<race.margin; });
  const size_t fallen=listed-seen.size();
  std::sort(seen.begin(),seen.end(),sampling::Higher);
  if (seen.size()>limit) seen.resize(limit);
  const double floor=std::exp(race.margin/o.temperature)*(1+kSlack);
  // All k tokens are known, or min-p excludes each unknown one and no nucleus depends on their mass.
  if (seen.size()==limit || (o.top_p==1 && floor<o.min_p))
    return sampling::FromCandidates(std::move(seen),o,true).KeyedSample(o.seed,position);
  if (o.top_p==1) return std::nullopt;
  double rest=double(limit-seen.size())*floor, sum=0;
  if (race.tail && tail) rest=std::min(rest,double(tail)*0x1p-32+double(fallen)*floor);
  for (auto& c : seen) sum+=c.value=std::exp((c.value-peak)/o.temperature);
  // A small tail alone does not fix the nucleus: its last token must be the same for each total in this range.
  return sampling::CertifiedNucleus(std::move(seen),sum*(1-kSlack),(sum+rest)*(1+kSlack),o,position,floor);
}

// Lowering the maximum can bring new tokens above the cutoff. In that case
// request full logits from the saved hidden row. A competitor can only lose mass.
inline std::optional<int> PacketDraw(const Packet& p, const sampling::Options& o,
                                     const sampling::PenaltyHistory& history, uint64_t position) {
  const Race race=TargetRace(o,false,false);
  if (!(race.temperature>0) || p.count<=0 || p.count>Packet::capacity ||
      (o.DryActive() && !history.Active())) return std::nullopt;
  std::vector<sampling::Candidate> candidates;
  candidates.reserve(p.count);
  const bool dry=history.DryMaxPenalty(o)>0;
  float peak=-INFINITY, adjusted=-INFINITY;
  for (int i=0;i<p.count;++i) {
    const auto [id,value]=p.items[i];
    if (unsigned(id)>=kVocab || !std::isfinite(value)) return std::nullopt;
    const float score=dry && history.Listed(id) ? history.Penalize(value,id,o) : value;
    peak=std::max(peak,value);
    adjusted=std::max(adjusted,score);
    candidates.push_back({id,score});
  }
  if (adjusted<peak) return std::nullopt;
  if (race.wide) return WideDraw(std::move(candidates),peak,p.tail,race,o,position);
  return sampling::FromCandidates(std::move(candidates),o).KeyedSample(o.seed,position);
}

// Grammar-aware draft trimming, uniquely-forced token drafting, and neural draft filter binding.
// Strictly gated on !exact && verify && (req_spec > 0 || req_lookup > 0) so AR & exact witnesses stay untouched.
// Preserves eligible neural_depth when an illegal lookup is fully cut and no forced continuation exists.
// Returns legal copied prefix length so forced tokens never credit CopySuffixGuard, PromptViews, or SpecStats.
inline int PrepareConstrainedDrafts(Constraint* grammar, bool verify, bool exact, int req_spec, int req_lookup,
                                    int remaining, int row_limit, int neural_depth, std::vector<int>& lookup_out,
                                    DecodeRow& row) {
  int copied = int(lookup_out.size());
  if (!grammar || !verify || exact || (req_spec <= 0 && req_lookup <= 0) || remaining <= 1) {
    row.lookup = lookup_out;
    row.depth = lookup_out.empty() ? neural_depth : 0;
    return copied;
  }
  if (!lookup_out.empty()) {
    CutDrafts(*grammar, lookup_out, true);
    copied = int(lookup_out.size());
  }
  const int cap = std::min({row_limit, std::max(req_spec, req_lookup), remaining - 1, kLookupRows - 1});
  if (grammar->Armed() && !grammar->Terminated() && int(lookup_out.size()) < cap) {
    grammar->ProposeForced(cap - int(lookup_out.size()), lookup_out, lookup_out);
  }
  row.lookup = lookup_out;
  row.depth = lookup_out.empty() ? neural_depth : 0;
  row.trim_drafts = &TrimConstraintDrafts;
  row.trim_ctx = grammar;
  return copied;
}
}  // namespace crucible::nemochonk
