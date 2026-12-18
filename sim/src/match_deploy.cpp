// Ported from crforge core/src/main/java/org/crforge/core/battle/{match,deploy,spawn}/* @ c82e2d0f (https://github.com/voonhous/crforge)
// Also cites core/src/main/java/org/crforge/core/battle/unit/PlayerCommands.java and
// core/src/main/java/org/crforge/core/pathfinding/grid/{TileMap,LaneAssignment}.java @ c82e2d0f

#include <crsim/match_deploy.hpp>

namespace crsim {

// ============================================================================
// PART 1: battle/match/
// ============================================================================

// --- Timeline ---
void Timeline::init(const BattleTimeline& timeline_row) noexcept {
    row = timeline_row;
    event_count = std::min(row.event_count, MAX_TIMELINE_EVENTS);
    for (int32_t i = 0; i < event_count; ++i) {
        events[i] = wrap_mul(row.event_times[i], 1000);
    }
    // Stable exchange sort by time (exact match to Timeline.java)
    for (int32_t i = 0; i < event_count; ++i) {
        for (int32_t j = i + 1; j < event_count; ++j) {
            if (events[j] < events[i]) {
                int32_t kept = events[i];
                events[i] = events[j];
                events[j] = kept;
            }
        }
    }
    last_tick = -1;
    time_ms = 0;
    first_advance = false;
    frozen = false;
    frozen_time_ms = 0;
    crowns_equal = true;
    forced_rate_steps = 0;

    section = 0;
    section_elapsed_ms = 0;
    section_length_ms = 0;
    section_type = TIMELINE_SECTION_NORMAL;

    rate = 0;
    rate_elapsed_ms = 0;
    rate_length_ms = 0;
    full_bar_ms = 0;

    cooldown = 0;
    cooldown_elapsed_ms = 0;
    cooldown_length_ms = 0;
    next_card_cooldown_ms = 0;

    events_passed = 0;
    load(0, 0, 0);
}

void Timeline::load(int32_t s, int32_t r, int32_t c) noexcept {
    if (s >= 0 && s < row.section_count) {
        section_length_ms = wrap_mul(row.section_lengths[s], 1000);
        section_type = row.section_types[s];
    }
    if (r >= 0 && r < row.rate_count) {
        rate_length_ms = wrap_mul(row.rate_lengths[r], 1000);
        full_bar_ms = row.full_bar_ms[r];
    }
    if (c >= 0 && c < row.cooldown_count) {
        cooldown_length_ms = wrap_mul(row.cooldown_lengths[c], 1000);
        next_card_cooldown_ms = row.cooldown_ms[c];
    }
}

void Timeline::advance(int32_t tick) noexcept {
    first_advance = false;
    if (last_tick == tick) {
        return;
    }
    if (last_tick < 0) {
        first_advance = true;
    }
    int32_t ms = wrap_mul(tick, TICK_MS);
    int32_t delta = wrap_sub(ms, time_ms);
    last_tick = tick;
    time_ms = ms;
    if (frozen) {
        delta = 0;
    }
    advance_section(delta);
    advance_rate(delta);
    advance_cooldown(delta);
    while (events_passed < event_count && events[events_passed] <= ms) {
        ++events_passed;
    }
}

void Timeline::advance_section(int32_t delta) noexcept {
    section_elapsed_ms = wrap_add(section_elapsed_ms, delta);
    if (section_elapsed_ms < section_length_ms || section_length_ms < 1) {
        return;
    }
    int32_t current = section;
    int32_t last = row.section_count - 1;
    int32_t limit = std::max(current, last);
    while (current != limit) {
        int32_t next_type = row.section_types[current + 1];
        if (next_type == TIMELINE_SECTION_BONUS_TIME) {
            break;
        }
        if (next_type == TIMELINE_SECTION_OVERTIME && !crowns_equal) {
            break;
        }
        section_elapsed_ms = wrap_sub(section_elapsed_ms, section_length_ms);
        section = current + 1;
        int32_t length = row.section_lengths[current + 1];
        load(current + 1, rate, cooldown);
        if (section_elapsed_ms < section_length_ms || length <= 0) {
            break;
        }
        ++current;
    }
}

void Timeline::advance_rate(int32_t delta) noexcept {
    rate_elapsed_ms = wrap_add(rate_elapsed_ms, delta);
    if (rate_elapsed_ms < rate_length_ms && forced_rate_steps < 1) {
        return;
    }
    int32_t current = rate;
    while (true) {
        if (rate_length_ms <= 0 && forced_rate_steps < 1) {
            break;
        }
        if (current >= row.rate_count - 1) {
            break;
        }
        rate_elapsed_ms = wrap_sub(rate_elapsed_ms, rate_length_ms);
        if (forced_rate_steps > 0) {
            rate_elapsed_ms = 0;
            --forced_rate_steps;
        }
        ++current;
        rate = current;
        load(section, current, cooldown);
        if (rate_elapsed_ms < rate_length_ms && forced_rate_steps <= 0) {
            break;
        }
    }
}

void Timeline::advance_cooldown(int32_t delta) noexcept {
    cooldown_elapsed_ms = wrap_add(cooldown_elapsed_ms, delta);
    if (cooldown_elapsed_ms < cooldown_length_ms || cooldown_length_ms < 1) {
        return;
    }
    int32_t current = cooldown;
    int32_t last = row.cooldown_count - 1;
    int32_t limit = std::max(current, last);
    while (current != limit) {
        cooldown_elapsed_ms = wrap_sub(cooldown_elapsed_ms, cooldown_length_ms);
        cooldown = current + 1;
        int32_t length = row.cooldown_lengths[current + 1];
        load(section, rate, current + 1);
        if (cooldown_elapsed_ms < cooldown_length_ms || length <= 0) {
            break;
        }
        ++current;
    }
}

void Timeline::freeze() noexcept {
    if (frozen) {
        return;
    }
    frozen = true;
    frozen_time_ms = time_ms;
}

bool Timeline::time_up() const noexcept {
    if (section_length_ms < 1 || section_elapsed_ms < section_length_ms) {
        return false;
    }
    if (section >= row.section_count - 1) {
        return true;
    }
    int32_t next_type = row.section_types[section + 1];
    return next_type == TIMELINE_SECTION_BONUS_TIME
        || (next_type == TIMELINE_SECTION_OVERTIME && !crowns_equal);
}

// --- SpellVariant ---
int32_t SpellVariant::pick(int32_t elixir, int32_t full_bar_ms, int32_t max_mana) const noexcept {
    if (!valid || option_count <= 0) {
        return -1;
    }
    int32_t free_val = wrap_mul(free_hundredths(elixir, max_mana), 100);
    int32_t ms_per_elixir = fixed::div_or_zero(full_bar_ms, max_mana);
    for (int32_t i = 0; i < option_count - 1; ++i) {
        const SpellVariant::Option& opt = options[i];
        int32_t mana = free_val;
        if (use_projected_time_summon && ms_per_elixir != 0 && opt.precast_pending_time_ms >= 1) {
            mana = wrap_add(mana, fixed::div(opt.precast_pending_time_ms, ms_per_elixir));
        }
        if (mana >= opt.trigger) {
            return i;
        }
    }
    return option_count - 1;
}

// --- MatchCard ---
bool MatchCard::find_form(int32_t kind_form, MatchCardRef& out) const noexcept {
    if (kind_form == MatchCard::BASIC_FORM) {
        out = self_ref();
        return true;
    }
    for (int32_t i = 0; i < evolved_form_count; ++i) {
        if (evolved_forms[i].form == kind_form) {
            out = evolved_forms[i];
            return true;
        }
    }
    return false;
}

MatchCardRef MatchCard::form_row(int32_t kind_form) const noexcept {
    MatchCardRef found{};
    if (find_form(kind_form, found)) {
        return found;
    }
    return self_ref();
}

bool MatchCard::has_form(int32_t kind_form) const noexcept {
    if (kind_form == MatchCard::BASIC_FORM) {
        return true;
    }
    for (int32_t i = 0; i < evolved_form_count; ++i) {
        if (evolved_forms[i].form == kind_form) {
            return true;
        }
    }
    return false;
}

// --- DeckShuffle ---
void DeckShuffle::seed(int32_t seed_val) noexcept {
    words[0] = seed_val;
    index = 0;
    for (int32_t i = 1; i < WORDS; ++i) {
        int32_t previous = words[i - 1];
        int32_t x = previous ^ (previous >> 30);
        words[i] = wrap_add(wrap_mul(x, 0x6c078965), 0x6c078965);
    }
}

int32_t DeckShuffle::next(int32_t bound) noexcept {
    if (bound < 1) {
        return 0;
    }
    if (index == 0) {
        for (int32_t i = 0; i < WORDS; ++i) {
            int32_t nxt = words[i == WORDS - 1 ? 0 : i + 1];
            int32_t far_w = words[i < 227 ? i + 397 : i - 227];
            int32_t y = (words[i] & static_cast<int32_t>(0x80000000u)) | (nxt & 0x7ffffffe);
            y = far_w ^ (y >> 1);
            words[i] = (nxt & 1) != 0 ? (y ^ static_cast<int32_t>(0x9908b0dfu)) : y;
        }
    }
    int32_t y = words[index];
    y ^= (y >> 11);
    y ^= static_cast<int32_t>((static_cast<uint32_t>(y) << 7) & 0x9d2c5680u);
    y ^= static_cast<int32_t>((static_cast<uint32_t>(y) << 15) & 0xefc60000u);
    y ^= (y >> 18);
    y &= 0x7fffffff;
    index = (index + 1) % WORDS;
    return y % bound;
}

namespace {

inline int32_t array_remove_at(int32_t* arr, int32_t& size, int32_t pos) noexcept {
    int32_t val = arr[pos];
    for (int32_t i = pos; i + 1 < size; ++i) {
        arr[i] = arr[i + 1];
    }
    --size;
    return val;
}

} // namespace

int32_t DeckShuffle::order(
    const DeckShuffleCard* cards,
    int32_t card_count,
    int32_t seed_val,
    int32_t* out_order) noexcept {
    int32_t n = std::min(card_count, MAX_SHUFFLE_SIZE);
    int32_t rest[MAX_SHUFFLE_SIZE] = {};
    int32_t rest_size = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (cards[i].present) {
            rest[rest_size++] = i;
        }
    }
    int32_t out_size = 0;
    int32_t held[MAX_SHUFFLE_SIZE] = {};
    int32_t held_size = 0;
    for (int32_t k = rest_size - 1; k >= 0; --k) {
        const DeckShuffleCard& card = cards[rest[k]];
        if (card.force_to_starting_hand) {
            out_order[out_size++] = array_remove_at(rest, rest_size, k);
        } else if (card.omit_from_starting_hand) {
            held[held_size++] = array_remove_at(rest, rest_size, k);
        }
    }
    DeckShuffle generator{};
    generator.seed(seed_val);
    while (rest_size > 0 && out_size < FIRST_DRAWS) {
        int32_t pick = generator.next(rest_size);
        out_order[out_size++] = array_remove_at(rest, rest_size, pick);
    }
    for (int32_t k = held_size - 1; k >= 0; --k) {
        rest[rest_size++] = array_remove_at(held, held_size, k);
    }
    while (rest_size > 0) {
        int32_t pick = generator.next(rest_size);
        out_order[out_size++] = array_remove_at(rest, rest_size, pick);
    }
    return out_size;
}

int32_t DeckShuffle::order(
    const MatchCard* deck,
    int32_t deck_size,
    int32_t seed_val,
    int32_t* out_order) noexcept {
    int32_t n = std::min(deck_size, MAX_SHUFFLE_SIZE);
    DeckShuffleCard cards[MAX_SHUFFLE_SIZE] = {};
    for (int32_t i = 0; i < n; ++i) {
        cards[i].present = deck[i].valid;
        cards[i].force_to_starting_hand = deck[i].force_to_starting_hand;
        cards[i].omit_from_starting_hand = deck[i].omit_from_starting_hand;
    }
    return order(cards, n, seed_val, out_order);
}

// --- Hand ---
void Hand::deal(const int32_t* order_arr, int32_t count) noexcept {
    int32_t n = std::min(count, MAX_DECK_SIZE);
    queue_size = 0;
    for (int32_t i = 0; i < n; ++i) {
        queue[queue_size++] = order_arr[i];
    }
    int32_t take = std::min(queue_size, HAND_SLOTS);
    for (int32_t k = 0; k < take; ++k) {
        slots[k] = array_remove_at(queue, queue_size, 0);
    }
}

int32_t Hand::slot_of(int32_t deck_index) const noexcept {
    for (int32_t k = 0; k < HAND_SLOTS; ++k) {
        if (slots[k] == deck_index) {
            return k;
        }
    }
    return -1;
}

bool Hand::rearrange(const int32_t* places, const int32_t* cards, int32_t count) noexcept {
    if (count < 0 || count > HAND_SLOTS + MAX_DECK_SIZE) {
        return false;
    }
    int32_t total_places = HAND_SLOTS + queue_size;
    int32_t now[HAND_SLOTS + MAX_DECK_SIZE] = {};
    int32_t given[HAND_SLOTS + MAX_DECK_SIZE] = {};
    for (int32_t i = 0; i < count; ++i) {
        int32_t place = places[i];
        if (place < 0 || place >= total_places) {
            return false;
        }
        now[i] = place < HAND_SLOTS ? slots[place] : queue[place - HAND_SLOTS];
        given[i] = cards[i];
    }
    std::sort(now, now + count);
    std::sort(given, given + count);
    for (int32_t i = 0; i < count; ++i) {
        if (now[i] != given[i]) {
            return false;
        }
    }
    for (int32_t i = 0; i < count; ++i) {
        int32_t place = places[i];
        if (place < HAND_SLOTS) {
            slots[place] = cards[i];
        } else {
            queue[place - HAND_SLOTS] = cards[i];
        }
    }
    return true;
}

int32_t Hand::remove_from_hand(int32_t slot) noexcept {
    if (slot < 0 || slot >= HAND_SLOTS || slots[slot] == HAND_EMPTY) {
        return HAND_EMPTY;
    }
    int32_t card = slots[slot];
    if (queue_size < MAX_DECK_SIZE) {
        queue[queue_size++] = card;
    }
    slots[slot] = HAND_EMPTY;
    return card;
}

int32_t Hand::refill(int32_t next_card_cooldown_ms) noexcept {
    int32_t left = cooldown_ms - TICK_MS;
    cooldown_ms = left > 0 ? left : 0;
    if (left > 0) {
        return -1;
    }
    for (int32_t k = 0; k < HAND_SLOTS; ++k) {
        if (slots[k] == HAND_EMPTY) {
            if (queue_size > 0) {
                slots[k] = array_remove_at(queue, queue_size, 0);
            }
            cooldown_ms = next_card_cooldown_ms;
            return k;
        }
    }
    return -1;
}

// --- MatchSide ---
void MatchSide::init(
    const MatchCard* cards,
    int32_t count,
    int32_t starting_elixir,
    const int32_t* flags) noexcept {
    *this = MatchSide{};
    deck_size = std::min(count, MAX_DECK_SIZE);
    for (int32_t i = 0; i < deck_size; ++i) {
        deck[i] = cards[i];
        slot_flags[i] = flags != nullptr ? flags[i] : 0;
    }
    elixir = wrap_mul(starting_elixir, ELIXIR_SCALE);
}

bool MatchSide::replace_deck(const MatchCard* cards, int32_t count) noexcept {
    if (count != deck_size) {
        return false;
    }
    for (int32_t i = 0; i < deck_size; ++i) {
        deck[i] = cards[i];
    }
    return true;
}

bool MatchSide::is_evolved(int32_t index) const noexcept {
    if (index < 0 || index >= deck_size) {
        return false;
    }
    MatchCardRef evo{};
    if (!deck[index].find_form(MatchCard::EVO_FORM, evo)) {
        return false;
    }
    int32_t need = evo.dark_elixir_cost;
    return need > 0 && evolution_counts[index] >= need;
}

EvolutionItem MatchSide::item(int32_t index) const noexcept {
    const MatchCard& card = deck[index];
    int32_t field = EVO_FIELD_NONE;
    if (is_evolved(index)) {
        field = EVO_FIELD_EVOLVED;
    } else if ((slot_flags[index] & SLOT_FLAG_HERO) != 0) {
        field = EVO_FIELD_HERO;
    }
    MatchCardRef spell = card.form_row(field);
    return EvolutionItem{index, field, spell, spell.cost, evolution_counts[index]};
}

int32_t MatchSide::visit(const Timeline& timeline, int32_t max_mana) noexcept {
    int32_t refilled = hand.refill(timeline.next_card_cooldown_ms);
    regenerate(timeline.full_bar_ms, max_mana);
    has_last_played_copy = has_last_played;
    last_played_copy = last_played;
    last_played_copy_field = last_played_field;
    last_played_copy_option = last_played_option;
    return refilled;
}

void MatchSide::regenerate(int32_t full_bar_ms, int32_t max_mana) noexcept {
    if (full_bar_ms == 0) {
        return;
    }
    if (production_stop_ms >= 1) {
        production_stop_ms = std::max(production_stop_ms, TICK_MS) - TICK_MS;
        return;
    }
    int32_t step = fixed::div(wrap_mul(max_mana, 500000), full_bar_ms);
    if (step < 1) {
        return;
    }
    add(step, max_mana);
}

void MatchSide::add(int32_t amount, int32_t max_mana) noexcept {
    int32_t cap = wrap_mul(max_mana, ELIXIR_SCALE);
    int32_t over = wrap_sub(wrap_add(elixir, amount), cap);
    if (over >= 1) {
        wasted = wrap_add(wasted, over);
    }
    int32_t total = wrap_add(elixir, amount);
    elixir = total > 0 ? std::min(total, cap) : 0;
}

void MatchSide::spend(int32_t amount) noexcept {
    int32_t s = std::min(amount, elixir);
    spent = wrap_add(spent, s);
    elixir = wrap_sub(elixir, s);
}

void MatchSide::play(int32_t index) noexcept {
    play(item(index));
}

void MatchSide::play(const EvolutionItem& it) noexcept {
    play_internal(it.index, it.cost, it.spell.elixir_production_stop_time_ms);
    count_evo(it.index, it.field);
    has_last_played = true;
    last_played = deck[it.index];
    last_played_field = it.field;
    last_played_option = -1;
}

void MatchSide::refused(const EvolutionItem& it) noexcept {
    count_evo(it.index, it.field);
}

void MatchSide::placement_refused(const EvolutionItem& it) noexcept {
    if (it.index >= 0 && it.index < deck_size && (slot_flags[it.index] & SLOT_FLAG_EVOLUTION) != 0) {
        counts_unknown[it.index] = 1;
    }
}

void MatchSide::count_evo(int32_t index, int32_t field) noexcept {
    if (index < 0 || index >= deck_size || (slot_flags[index] & SLOT_FLAG_EVOLUTION) == 0) {
        return;
    }
    if (field != 0) {
        evolution_counts[index] = 0;
    } else if (evolution_counts[index] < deck[index].form_row(MatchCard::EVO_FORM).dark_elixir_cost) {
        ++evolution_counts[index];
    }
}

void MatchSide::play_variant(const VariantItem& it) noexcept {
    play_internal(it.index, it.cost, it.elixir_production_stop_time_ms);
    has_last_played = true;
    last_played = deck[it.index];
    last_played_field = 0;
    last_played_option = it.option;
}

void MatchSide::play_mirror(const MirrorItem& it) noexcept {
    play_internal(it.index, it.cost, it.repeats.elixir_production_stop_time_ms);
    count_evo(it.index, it.field);
}

void MatchSide::mirror_refused(const MirrorItem& it) noexcept {
    if (it.index >= 0 && it.index < deck_size && (slot_flags[it.index] & SLOT_FLAG_EVOLUTION) != 0) {
        counts_unknown[it.index] = 1;
    }
}

void MatchSide::play_internal(
    int32_t index, int32_t cost, int32_t production_stop_time_ms) noexcept {
    int32_t s = cost > 0 ? std::min(wrap_mul(cost, ELIXIR_SCALE), elixir) : 0;
    spent = wrap_add(spent, s);
    elixir = wrap_sub(elixir, s);
    if (production_stop_time_ms >= 1) {
        production_stop_ms = production_stop_time_ms;
    }
    hand.remove_from_hand(hand.slot_of(index));
    ++deploy_counter;
}

// --- LadderMatch ---
bool LadderMatch::check_slots(
    const MatchCard* deck, int32_t deck_size, const int32_t* flags) noexcept {
    if (deck_size < 0 || deck_size > MAX_DECK_SIZE) {
        return false;
    }
    for (int32_t index = 0; index < deck_size; ++index) {
        int32_t flag = flags != nullptr ? flags[index] : 0;
        const MatchCard& card = deck[index];
        if (flag < 0 || flag > (SLOT_FLAG_EVOLUTION | SLOT_FLAG_HERO)) {
            return false;
        }
        if (flag == 0) {
            continue;
        }
        if (card.variant.valid) {
            return false;
        }
        if (card.mirror && flag == (SLOT_FLAG_EVOLUTION | SLOT_FLAG_HERO)) {
            return false;
        }
        if (card.kind != MatchCardKind::TROOP) {
            bool spell_or_building =
                card.kind == MatchCardKind::SPELL || card.kind == MatchCardKind::BUILDING;
            if ((flag & SLOT_FLAG_HERO) != 0 && !spell_or_building) {
                return false;
            }
            if ((flag & SLOT_FLAG_HERO) != 0 && !card.mirror && !card.has_form(MatchCard::HERO_FORM)) {
                return false;
            }
            if (!spell_or_building) {
                return false;
            }
        }
        if ((flag & SLOT_FLAG_EVOLUTION) != 0) {
            int32_t copies = 0;
            for (int32_t j = 0; j < deck_size; ++j) {
                if (deck[j].card_id == card.card_id) {
                    ++copies;
                }
            }
            if (copies > 1) {
                return false;
            }
        }
    }
    return true;
}

bool LadderMatch::slot_holds(const MatchCard& card, int32_t flags) noexcept {
    return check_slots(&card, 1, &flags);
}

bool LadderMatch::init(
    const LadderMatchConfig& cfg,
    const MatchCard* deck0,
    int32_t deck0_size,
    const int32_t* flags0,
    int32_t player_word0,
    const MatchCard* deck1,
    int32_t deck1_size,
    const int32_t* flags1,
    int32_t player_word1,
    BattleRandom& rng,
    const int32_t* excl0,
    int32_t excl0_count,
    const int32_t* excl1,
    int32_t excl1_count) noexcept {
    if (!check_slots(deck0, deck0_size, flags0) || !check_slots(deck1, deck1_size, flags1)) {
        return false;
    }
    *this = LadderMatch{};
    timeline.init(cfg.timeline);
    max_mana = cfg.max_mana;
    mirror_level_offset = cfg.mirror_level_offset;
    mirror_evo_level_offset = cfg.mirror_evo_level_offset;
    start_cooldown_ticks = cfg.start_cooldown_ticks;
    end_delay_ms = cfg.end_delay_ms;
    arena_length = cfg.arena_length;

    const MatchCard* decks[2] = {deck0, deck1};
    int32_t deck_sizes[2] = {deck0_size, deck1_size};
    const int32_t* flags[2] = {flags0, flags1};
    int32_t player_words[2] = {player_word0, player_word1};
    const int32_t* excls[2] = {excl0, excl1};
    int32_t excl_counts[2] = {excl0_count, excl1_count};

    for (int32_t side = 0; side < 2; ++side) {
        int32_t ec = excls[side] != nullptr ? std::min(excl_counts[side], MAX_EXCLUDED_EVOLUTIONS) : 0;
        excluded_evolution_count[side] = ec;
        for (int32_t i = 0; i < ec; ++i) {
            excluded_evolutions[side][i] = excls[side][i];
        }
        sides[side].init(decks[side], deck_sizes[side], timeline.row.starting_elixir, flags[side]);
        int32_t draw = rng.next(MATCH_SHUFFLE_BOUND);
        shuffle_draws[side] = draw;
        int32_t order_buf[MAX_SHUFFLE_SIZE] = {};
        int32_t order_len = DeckShuffle::order(
            sides[side].deck,
            sides[side].deck_size,
            wrap_add(draw, player_words[side]),
            order_buf);
        sides[side].hand.deal(order_buf, order_len);
    }
    return true;
}

bool LadderMatch::is_excluded_evolution(int32_t side, int32_t card_id) const noexcept {
    int32_t n = excluded_evolution_count[side];
    for (int32_t i = 0; i < n; ++i) {
        if (excluded_evolutions[side][i] == card_id) {
            return true;
        }
    }
    return false;
}

int32_t LadderMatch::crowns(int32_t side, const MatchTowerState& towers) const noexcept {
    int32_t other = 1 - side;
    if (!towers.king_alive[other]) {
        return 3;
    }
    return 2 - std::min(towers.princess_count[other], 2);
}

bool LadderMatch::decided(const MatchTowerState& towers) const noexcept {
    if (end_timer_ms > 0) {
        return true;
    }
    if (!towers.king_alive[0] || !towers.king_alive[1]) {
        return true;
    }
    if (timeline.overtime() && crowns(0, towers) != crowns(1, towers)) {
        return true;
    }
    return timeline.time_up();
}

bool LadderMatch::is_over(const MatchTowerState& towers) const noexcept {
    return decided(towers) && end_timer_ms >= end_delay_ms;
}

bool LadderMatch::tiebreaker_armed(const MatchTowerState& towers) const noexcept {
    return crowns(0, towers) == crowns(1, towers) && !tiebreak_done && !ended;
}

void LadderMatch::before_commands(const MatchTowerState& towers) noexcept {
    if (decided(towers) && !tiebreaker_armed(towers)) {
        end(towers);
    }
}

bool LadderMatch::replaces_step(
    const MatchTowerState& towers, const TiebreakCallbacks& cb) {
    if (!decided(towers) || !tiebreaker_armed(towers)) {
        return false;
    }
    int32_t before = tiebreak_ms;
    tiebreak_ms = wrap_add(tiebreak_ms, TICK_MS);
    if (cb.set_hits_held != nullptr) {
        cb.set_hits_held(cb.ctx, true);
    }
    last_ticked = false;
    MatchTowerState cur = towers;
    if (before <= MATCH_CLEARING_UNTIL_MS) {
        if (cb.clear_field != nullptr && cb.clear_field(cb.ctx) >= 1) {
            bool ticked = cb.run_update != nullptr ? cb.run_update(cb.ctx) : false;
            if (cb.read_towers != nullptr) {
                cb.read_towers(cb.ctx, cur);
            }
            after_update(ticked, cur);
        }
    } else if (before >= MATCH_DRAIN_FROM_MS) {
        int32_t step = drain_step(lowest_tower(cur));
        if (cb.drain_towers != nullptr) {
            cb.drain_towers(cb.ctx, step);
        }
        if (cb.read_towers != nullptr) {
            cb.read_towers(cb.ctx, cur);
        }
        if (lowest_tower(cur) < 1 || lowest_tied(cur)) {
            if (cb.holder_cleanup != nullptr) {
                cb.holder_cleanup(cb.ctx);
            }
            tiebreak_done = true;
        }
    }
    if (cb.step_end_drain_cleanup != nullptr) {
        cb.step_end_drain_cleanup(cb.ctx);
    }
    if (cb.run_commands != nullptr) {
        cb.run_commands(cb.ctx);
    }
    return true;
}

MatchUpdateResult LadderMatch::update(int32_t tick, const MatchTowerState& towers) noexcept {
    MatchUpdateResult res{};
    timeline.set_crowns_equal(crowns(0, towers) == crowns(1, towers));
    timeline.advance(tick);
    for (int32_t side = 0; side < 2; ++side) {
        if (!towers.king_alive[side]) {
            circle_ms = wrap_add(circle_ms, TICK_MS);
            int32_t duration = end_delay_ms / 2;
            int32_t radius = arena_length;
            if (duration >= 1) {
                radius = fixed::div(
                    wrap_mul(arena_length, std::min(circle_ms, duration)), duration);
            }
            res.fallen_king_mask |= static_cast<uint8_t>(1u << side);
            res.circle_radius[side] = radius;
        }
    }
    if (end_timer_ms >= 1) {
        end_timer_ms = wrap_add(end_timer_ms, TICK_MS);
        if (decided(towers) && end_timer_ms >= end_delay_ms) {
            res.tick_entities = false;
            return res;
        }
    }
    res.tick_entities = true;
    return res;
}

void LadderMatch::after_tick(bool ticked, const MatchTowerState& towers) noexcept {
    after_update(ticked, towers);
    if (decided(towers) && !tiebreaker_armed(towers)) {
        end(towers);
    }
}

void LadderMatch::after_update(bool ticked, const MatchTowerState& towers) noexcept {
    last_ticked = ticked;
    if (ticked) {
        timeline.set_crowns_equal(crowns(0, towers) == crowns(1, towers));
    }
}

void LadderMatch::end(const MatchTowerState& towers) noexcept {
    if (ended) {
        return;
    }
    ended = true;
    timeline.freeze();
    end_timer_ms = 1;
    int32_t taken0 = crowns(0, towers);
    int32_t taken1 = crowns(1, towers);
    winner = taken0 < taken1 ? 1 : (taken0 > taken1 ? 0 : -1);
}

int32_t LadderMatch::king_visit(int32_t side) noexcept {
    return sides[side & 1].visit(timeline, max_mana);
}

int32_t LadderMatch::lowest_tower(int32_t side, const MatchTowerState& towers) noexcept {
    int32_t lowest = towers.king_hp[side];
    int32_t count = std::min(towers.princess_count[side], 2);
    for (int32_t i = 0; i < count; ++i) {
        lowest = std::min(lowest, towers.princess_hp[side][i]);
    }
    return lowest;
}

int32_t LadderMatch::lowest_tower(const MatchTowerState& towers) noexcept {
    return std::min(lowest_tower(0, towers), lowest_tower(1, towers));
}

bool LadderMatch::lowest_tied(const MatchTowerState& towers) noexcept {
    return lowest_tower(0, towers) == lowest_tower(1, towers);
}

bool LadderMatch::circle_inside(
    int32_t px, int32_t py, int32_t cx, int32_t cy, int32_t radius) noexcept {
    int32_t dx = wrap_sub(cx, px);
    int32_t dy = wrap_sub(cy, py);
    if (dx > radius || dx < -radius || dy > radius || dy < -radius) {
        return false;
    }
    uint32_t dist2 = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    uint32_t rad2 = static_cast<uint32_t>(wrap_mul(radius, radius));
    return dist2 <= rad2;
}

int32_t LadderMatch::deck_index(int32_t side, int32_t card_id) const noexcept {
    const MatchSide& ms = sides[side];
    for (int32_t k = 0; k < HAND_SLOTS; ++k) {
        int32_t idx = ms.hand.slots[k];
        if (idx != HAND_EMPTY && idx >= 0 && idx < ms.deck_size && ms.deck[idx].card_id == card_id) {
            return idx;
        }
    }
    for (int32_t idx = 0; idx < ms.deck_size; ++idx) {
        if (ms.deck[idx].card_id == card_id) {
            return idx;
        }
    }
    return -1;
}

int32_t LadderMatch::gate(
    int32_t side, int32_t index, int32_t tick, const MatchTowerState& towers) const noexcept {
    const MatchCard& card = sides[side].deck[index];
    return gate(side, index, card.cost, tick, towers);
}

int32_t LadderMatch::gate(
    int32_t side,
    int32_t index,
    int32_t cost,
    int32_t tick,
    const MatchTowerState& towers) const noexcept {
    const MatchSide& ms = sides[side];
    if (decided(towers)) {
        return MATCH_GATE_OVER;
    }
    if (!towers.king_alive[side]) {
        return MATCH_GATE_KING_DEAD;
    }
    int32_t slot = ms.hand.slot_of(index);
    if (slot < 0 || slot >= HAND_SLOTS) {
        return MATCH_GATE_NOT_IN_HAND;
    }
    if (tick < start_cooldown_ticks) {
        return MATCH_GATE_START_COOLDOWN;
    }
    if (ms.whole_elixir() < cost) {
        return MATCH_GATE_NOT_ENOUGH_ELIXIR;
    }
    return MATCH_GATE_OK;
}

EvolutionItem LadderMatch::item(int32_t side, int32_t index) const noexcept {
    return sides[side].item(index);
}

MirrorItem LadderMatch::mirror_item(int32_t side, int32_t index, int32_t level) const noexcept {
    const MatchSide& ms = sides[side];
    return build_mirror_item(
        side,
        index,
        level,
        ms.has_last_played_copy,
        ms.last_played_copy,
        ms.last_played_copy_field,
        ms.last_played_copy_option);
}

MirrorItem LadderMatch::mirror_item_of(
    int32_t side, int32_t index, int32_t level, const EvolutionItem& played) const noexcept {
    const MatchCard& card = sides[side].deck[played.index];
    if (card.mirror || card.variant.valid) {
        MirrorItem invalid{};
        invalid.valid = false;
        return invalid;
    }
    return build_mirror_item(side, index, level, true, card, played.field, -1);
}

MirrorItem LadderMatch::build_mirror_item(
    int32_t side,
    int32_t index,
    int32_t level,
    bool has_last,
    const MatchCard& last,
    int32_t field,
    int32_t option) const noexcept {
    const MatchSide& ms = sides[side];
    const MatchCard& mirror = ms.deck[index];
    if (!mirror.mirror) {
        MirrorItem invalid{};
        invalid.valid = false;
        return invalid;
    }
    EvolutionItem own = ms.item(index);
    int32_t mirror_level_field = level - 1;
    if (!has_last) {
        return MirrorItem{
            index,
            false,
            MatchCardRef{},
            mirror_level_field,
            mirror_level_field,
            mirror.cost,
            own.field,
            own.count,
            true
        };
    }
    MatchCardRef evolved{};
    bool has_evo = last.find_form(MatchCard::EVO_FORM, evolved);
    bool evolved_repeat = own.field == EVO_FIELD_EVOLVED
        && has_evo
        && !is_excluded_evolution(side, evolved.card_id);
    if (evolved_repeat && !last.mirror_uses_root_spell) {
        MirrorItem invalid{};
        invalid.valid = false;
        return invalid;
    }
    MatchCardRef source{};
    if (evolved_repeat) {
        source = evolved;
    } else if (!repeated_card(last, field, option, source)) {
        MirrorItem invalid{};
        invalid.valid = false;
        return invalid;
    }
    int32_t offset = evolved_repeat ? mirror_evo_level_offset : mirror_level_offset;
    int32_t level_field = std::max(mirror_level_field + offset, 0);
    if (level_field >= (1 << MATCH_LEVEL_FIELD_BITS)) {
        MirrorItem invalid{};
        invalid.valid = false;
        return invalid;
    }
    return MirrorItem{
        index,
        true,
        source,
        mirror_level_field,
        level_field,
        std::min(mirror.cost + source.cost, max_mana),
        own.field,
        own.count,
        true
    };
}

bool LadderMatch::repeated_card(
    const MatchCard& last, int32_t field, int32_t played, MatchCardRef& out) noexcept {
    if (field == EVO_FIELD_HERO) {
        out = last.form_row(MatchCard::HERO_FORM);
        return true;
    }
    if (last.variant.valid) {
        if (last.mirror_uses_root_spell) {
            return false;
        }
        if (played < 0 || played >= last.variant.option_count) {
            return false;
        }
        const SpellVariant::Option& opt = last.variant.options[played];
        out = MatchCardRef{
            opt.spell_id,
            opt.cost,
            opt.elixir_production_stop_time_ms,
            0,
            MatchCard::BASIC_FORM,
            true,
            true
        };
        return true;
    }
    if (!last.mirror_uses_root_spell && field != 0) {
        return false;
    }
    out = last.self_ref();
    return true;
}

int32_t LadderMatch::pick_option(int32_t side, int32_t card_id, int32_t promised) const noexcept {
    int32_t idx = deck_index(side, card_id);
    if (idx < 0) {
        return -1;
    }
    const SpellVariant& variant = sides[side].deck[idx].variant;
    if (!variant.valid) {
        return -1;
    }
    int32_t free_val = wrap_sub(sides[side].elixir, wrap_mul(promised, ELIXIR_SCALE));
    return variant.pick(free_val, timeline.full_bar_ms, max_mana);
}

VariantItem LadderMatch::variant_item(int32_t side, int32_t index, int32_t option) const noexcept {
    const MatchCard& card = sides[side].deck[index];
    if (!card.variant.valid || option < 0 || option >= card.variant.option_count) {
        return VariantItem{};
    }
    const SpellVariant::Option& picked = card.variant.options[option];
    return VariantItem{
        index,
        option,
        picked.spell_id,
        picked.cost,
        picked.elixir_production_stop_time_ms,
        true
    };
}

void LadderMatch::play(int32_t side, int32_t index) noexcept {
    sides[side].play(index);
}

void LadderMatch::play(int32_t side, const EvolutionItem& it) noexcept {
    sides[side].play(it);
}

void LadderMatch::refused(int32_t side, const EvolutionItem& it) noexcept {
    sides[side].refused(it);
}

void LadderMatch::placement_refused(int32_t side, const EvolutionItem& it) noexcept {
    sides[side].placement_refused(it);
}

void LadderMatch::mirror_refused(int32_t side, const MirrorItem& it) noexcept {
    sides[side].mirror_refused(it);
}

void LadderMatch::play_mirror(int32_t side, const MirrorItem& it) noexcept {
    if (!it.has_repeats) {
        return;
    }
    sides[side].play_mirror(it);
}

void LadderMatch::play_variant(int32_t side, const VariantItem& it) noexcept {
    sides[side].play_variant(it);
}

// ============================================================================
// PART 2: battle/deploy/ + LaneAssignment
// ============================================================================

int32_t deploy_lane_assignment(
    const CellMapView& map, int32_t x, int32_t y, int32_t reference_x, int32_t flag) noexcept {
    if (map.width < 1 || map.height < 1 || map.cells == nullptr) {
        return 0;
    }
    int32_t col = fixed::div(x, DEPLOY_CELL_UNITS);
    int32_t row = fixed::div(y, DEPLOY_CELL_UNITS);
    if (reference_x == -1 || (flag & 1) != 0) {
        int32_t best = 0;
        int32_t best_dist = INT32_MAX_VAL;
        for (int32_t scan_col = 0; scan_col < map.width; ++scan_col) {
            for (int32_t scan_row = 0; scan_row < map.height; ++scan_row) {
                int32_t road_id = static_cast<int32_t>(map.bits(scan_col, scan_row) & DEPLOY_ROAD_ID_MASK);
                if (road_id < 1) {
                    continue;
                }
                int32_t dx = scan_col - col;
                int32_t dy = scan_row - row;
                int32_t dist = dy * dy + dx * dx;
                if (dist < best_dist) {
                    best = road_id;
                    best_dist = dist;
                }
            }
        }
        return best;
    }

    int32_t shifted_col = fixed::div(wrap_add(x, 5), DEPLOY_CELL_UNITS);
    int32_t reference_col = fixed::div(reference_x, DEPLOY_CELL_UNITS);
    int32_t half = fixed::div(map.width, 2);

    int32_t nearest_to_pos = 0;
    int32_t dist_to_pos = INT32_MAX_VAL;
    int32_t nearest_to_ref = -1;
    int32_t dist_to_ref = INT32_MAX_VAL;
    bool opposite_halves = false;

    for (int32_t scan_col = 0; scan_col < map.width; ++scan_col) {
        for (int32_t scan_row = 0; scan_row < map.height; ++scan_row) {
            int32_t road_id = static_cast<int32_t>(map.bits(scan_col, scan_row) & DEPLOY_ROAD_ID_MASK);
            if (road_id < 1) {
                continue;
            }
            int32_t dy = scan_row - row;
            int32_t dy2 = dy * dy;
            int32_t dr = scan_col - reference_col;
            int32_t dp = scan_col - col;
            int32_t dist_from_ref = dy2 + dr * dr;
            int32_t dist_from_pos = dy2 + dp * dp;
            if (dist_from_ref < dist_to_ref) {
                nearest_to_ref = road_id;
                dist_to_ref = dist_from_ref;
            }
            bool closer = dist_from_pos <= dist_to_pos;
            if (dist_from_pos < dist_to_pos) {
                nearest_to_pos = road_id;
                dist_to_pos = dist_from_pos;
            }
            if (closer && !opposite_halves) {
                if (reference_x > x) {
                    opposite_halves = reference_col > half && shifted_col <= half;
                } else if (reference_x == x) {
                    opposite_halves = false;
                } else {
                    opposite_halves = reference_col < half && shifted_col >= half;
                }
            }
        }
    }

    if (opposite_halves && nearest_to_pos == nearest_to_ref) {
        if (nearest_to_ref == 1) {
            return 2;
        }
        return nearest_to_ref == 2 ? 1 : nearest_to_ref;
    }
    return nearest_to_pos;
}

// --- DeployCard ---
const DeployUnitInfo& DeployCard::unit_at(int32_t index) const noexcept {
    int32_t list_index = index - primary_count() - secondary_total();
    if (list_index >= 0 && list_index < listed_count) {
        return listed[list_index].unit;
    }
    return (index < count || !has_secondary) ? unit : secondary;
}

const DeployUnitInfo* DeployCard::placement_unit() const noexcept {
    if (is_spell() || has_search_unit) {
        return has_search_unit ? &search_unit : nullptr;
    }
    return &unit;
}

const DeployUnitInfo* DeployCard::champion() const noexcept {
    if (has_unit && unit.champion) {
        return &unit;
    }
    if (has_secondary && secondary.champion) {
        return &secondary;
    }
    for (int32_t i = 0; i < listed_count; ++i) {
        if (listed[i].unit.champion) {
            return &listed[i].unit;
        }
    }
    return nullptr;
}

DeployCard DeployCard::with_staggers(int32_t delay_ms, int32_t delay_second_ms) const noexcept {
    DeployCard copy = *this;
    copy.summon_deploy_delay_ms = delay_ms;
    copy.summon_deploy_delay_second_ms = delay_second_ms;
    return copy;
}

DeployCard DeployCard::with_stagger_of(const DeployCard& deck_card) const noexcept {
    return with_staggers(deck_card.summon_deploy_delay_ms, deck_card.summon_deploy_delay_second_ms);
}

// --- MapCheck ---
int32_t MapCheck::check(
    const CellMapView& map, const DeployCard& card, int32_t x, int32_t y) noexcept {
    if (card.is_spell()) {
        return MAP_CHECK_OK;
    }
    if (x < -499) {
        return MAP_CHECK_LEFT_OF_MAP;
    }
    int32_t row = fixed::div(y, DEPLOY_CELL_UNITS);
    if (row < 0) {
        return MAP_CHECK_ABOVE_MAP;
    }
    int32_t col = fixed::div(x, DEPLOY_CELL_UNITS);
    if (col >= map.width) {
        return MAP_CHECK_RIGHT_OF_MAP;
    }
    if (row >= map.height) {
        return MAP_CHECK_BELOW_MAP;
    }
    return cell_ok(map, col, row, card) ? MAP_CHECK_OK : MAP_CHECK_CELL_BLOCKED;
}

bool MapCheck::cell_ok(
    const CellMapView& map, int32_t col, int32_t row, const DeployCard& card) noexcept {
    uint8_t bits = map.bits(col, row);
    if ((bits & DEPLOY_WATER_BIT) != 0) {
        return card.can_place_on_water;
    }
    return (bits & DEPLOY_NOT_PLACEABLE_MASK) == 0 || card.can_place_on_buildings;
}

// --- DeployMask ---
namespace {

void deploy_mask_row_limits(
    DeployMaskGrid& grid, int32_t stride, int32_t rows, int32_t start_y, int32_t end_y) noexcept {
    if (end_y == start_y) {
        return;
    }
    if (start_y >= 1 && stride >= 1) {
        int32_t limit = std::min(start_y, rows);
        for (int32_t r = 0; r < limit; ++r) {
            std::memset(&grid.open[r * stride], 0, static_cast<size_t>(stride));
        }
    }
    int32_t first = (end_y == 0) ? rows : end_y;
    if (rows - first > 0 && stride >= 1) {
        for (int32_t r = first; r < rows; ++r) {
            std::memset(&grid.open[r * stride], 0, static_cast<size_t>(stride));
        }
    }
}

void deploy_mask_mark_box(
    DeployMaskGrid& grid,
    int32_t stride,
    int32_t rows,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    uint8_t value) noexcept {
    if (w == 0) {
        return;
    }
    int32_t r0 = fixed::div(wrap_sub(y, wrap_mul(500, h)), 1000);
    int32_t r1 = fixed::div(wrap_add(y, wrap_mul(500, h)), 1000);
    int32_t c0 = fixed::div(wrap_sub(x, wrap_mul(500, w)), 1000);
    int32_t c1 = fixed::div(wrap_add(x, wrap_mul(500, w)), 1000);
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    for (int32_t r = r0; r < r1; ++r) {
        if (r < 0 || r >= rows) {
            continue;
        }
        for (int32_t c = c0; c < c1; ++c) {
            if (c >= 0 && c < stride) {
                grid.open[r * stride + c] = value;
            }
        }
    }
}

struct MaskBox {
    bool present = false;
    int32_t w = 0;
    int32_t h = 0;
    uint8_t value = 0;
};

MaskBox deploy_mask_box(
    const MaskEntity& e,
    bool own_team0,
    bool enemy_ok,
    bool on_buildings,
    bool touchdown,
    int32_t start_y,
    int32_t end_y) noexcept {
    if (!DeployMask::reads(e)) {
        return {};
    }
    bool same_rows = (start_y == end_y);
    bool enemy = (e.team() == 0) != own_team0;
    auto no_deploy_box = [&]() noexcept -> MaskBox {
        int32_t h = touchdown ? (e.no_deploy_size_h - 12) : e.no_deploy_size_h;
        return MaskBox{true, e.no_deploy_size_w, h, 0};
    };
    if (on_buildings) {
        bool to_box = e.summoner ? (same_rows && enemy) : (same_rows && enemy && e.summoner_tower);
        if (to_box && !enemy_ok) {
            return no_deploy_box();
        }
        if (e.building || e.no_deploy_size_w > 0) {
            return {};
        }
    }
    if (same_rows && enemy && e.no_deploy_size_w >= 1 && !enemy_ok) {
        return no_deploy_box();
    }
    return MaskBox{true, e.footprint, e.footprint, 0};
}

} // namespace

DeployMaskGrid DeployMask::build(
    int32_t stride,
    int32_t rows,
    const MaskEntity* entities,
    int32_t entity_count,
    bool own_team0,
    bool enemy_ok,
    bool on_buildings,
    bool touchdown,
    bool full_lane,
    int32_t start_y,
    int32_t end_y) noexcept {
    DeployMaskGrid grid{};
    grid.stride = stride > 0 ? stride : 0;
    grid.rows = rows > 0 ? rows : 0;
    int32_t total = grid.stride * grid.rows;
    if (total > MAX_DEPLOY_MASK_TILES) {
        total = MAX_DEPLOY_MASK_TILES;
    }
    if (total > 0) {
        std::memset(grid.open, 1, static_cast<size_t>(total));
    }
    deploy_mask_row_limits(grid, grid.stride, grid.rows, start_y, end_y);
    for (int32_t i = 0; i < entity_count; ++i) {
        MaskBox box = deploy_mask_box(
            entities[i], own_team0, enemy_ok, on_buildings, touchdown, start_y, end_y);
        if (box.present) {
            deploy_mask_mark_box(
                grid, grid.stride, grid.rows, entities[i].x, entities[i].y, box.w, box.h, box.value);
        }
    }
    if (full_lane) {
        for (int32_t r = 0; r < grid.rows; ++r) {
            bool whole = true;
            for (int32_t c = 0; c < grid.stride; ++c) {
                whole = whole && (grid.open[r * grid.stride + c] != 0);
            }
            if (!whole) {
                std::memset(&grid.open[r * grid.stride], 0, static_cast<size_t>(grid.stride));
            }
        }
    }
    return grid;
}

// --- PlacementSearch ---
namespace {

inline bool placement_character_snap(const DeployCard& card) noexcept {
    return card.placement_unit() != nullptr && !card.spell_as_deploy;
}

inline int32_t placement_search_footprint(const DeployCard& card) noexcept {
    return (placement_character_snap(card) && card.placement_unit()->building)
        ? PlacementSearch::footprint(*card.placement_unit())
        : 1;
}

inline int32_t placement_snapped(const DeployCard& card, int32_t v) noexcept {
    return placement_character_snap(card)
        ? PlacementSearch::snap(*card.placement_unit(), v)
        : ((v / 1000) * 1000 + 500);
}

bool placement_legal(
    const CellMapView& map,
    const DeployCard& card,
    const DeployMaskGrid& mask_grid,
    int32_t hw,
    int32_t hh,
    int32_t fp,
    int32_t margin,
    int32_t px,
    int32_t py) noexcept {
    int32_t half = 500 * fp;
    int32_t xlo = (px - half) / 1000;
    int32_t xhi = (px + half) / 1000;
    int32_t ylo = (py - half) / 1000;
    int32_t yhi = (py + half) / 1000;
    if (xlo >= xhi) {
        return true;
    }
    int32_t available = std::max(hh, ylo) - ylo;
    static constexpr int32_t kSubCells[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    for (int32_t col = xlo; col < xhi; ++col) {
        if (ylo >= yhi) {
            continue;
        }
        if (col < margin || col >= hw - margin) {
            return false;
        }
        if (py - half < -999) {
            return false;
        }
        int32_t left = available;
        for (int32_t row = ylo; row < yhi; ++row) {
            if (left == 0) {
                return false;
            }
            if (mask_grid.open[row * hw + col] == 0) {
                return false;
            }
            for (int32_t s = 0; s < 4; ++s) {
                if (!MapCheck::cell_ok(map, 2 * col + kSubCells[s][0], 2 * row + kSubCells[s][1], card)) {
                    return false;
                }
            }
            --left;
        }
    }
    return true;
}

} // namespace

MaskEntity PlacementSearch::mask_entity(
    const DeployUnitInfo& data, int32_t side, int32_t x, int32_t y, bool alive) noexcept {
    return MaskEntity{
        alive,
        side,
        x,
        y,
        data.summoner_tower,
        data.king,
        data.building,
        data.no_deploy_size_w,
        data.no_deploy_size_h,
        footprint(data)
    };
}

DeployMaskGrid PlacementSearch::mask(
    const CellMapView& map,
    const DeployCard& card,
    int32_t side,
    const MaskEntity* entities,
    int32_t entity_count) noexcept {
    return DeployMask::build(
        map.width >> 1,
        map.height >> 1,
        entities,
        entity_count,
        (side & 1) == 0,
        card.can_deploy_on_enemy_side,
        card.can_place_on_buildings,
        false,
        card.full_lane_deploy,
        card.deploy_start_y,
        card.deploy_end_y);
}

bool PlacementSearch::find(
    const CellMapView& map,
    const DeployCard& card,
    int32_t x,
    int32_t y,
    int32_t side,
    const DeployMaskGrid& mask_grid,
    bool symmetrical_snap,
    Vec2i& out_pos) noexcept {
    int32_t w = map.width;
    int32_t h = map.height;
    int32_t xmax = w * 500 - 1;
    int32_t ymax = h * 500 - 1;
    int32_t cx = x > 0 ? std::min(x, xmax) : 0;
    int32_t cy = y > 0 ? std::min(y, ymax) : 0;
    int32_t hw = w >> 1;
    int32_t hh = h >> 1;
    const DeployUnitInfo* unit = card.placement_unit();
    int32_t fp = placement_search_footprint(card);
    int32_t sx = placement_snapped(card, cx);
    int32_t sy = placement_snapped(card, cy);
    int32_t margin = card.deploy_w_tile_margin;

    int64_t best = INT32_MAX_VAL;
    int32_t bx = 0;
    int32_t by = 0;
    int32_t limit = PLACE_RING_LIMIT;
    for (int32_t r = 0; ; ++r) {
        int32_t count = (r == 0) ? 1 : (2 * r);
        int32_t k_max = (r == 0) ? 1 : 4;
        for (int32_t j = 0; j < count; ++j) {
            for (int32_t k = 0; k < k_max; ++k) {
                int32_t dx = 0;
                int32_t dy = 0;
                if ((k & 1) == 0) {
                    dx = j - r;
                    dy = -r;
                } else {
                    dx = -r;
                    dy = r - j;
                }
                if (k > 1) {
                    dx = -dx;
                    dy = -dy;
                }
                int32_t px = sx + dx * 1000;
                int32_t py = sy + dy * 1000;
                if (!placement_legal(map, card, mask_grid, hw, hh, fp, margin, px, py)) {
                    continue;
                }
                int32_t d = squared_distance(px, py, cx, cy);
                if (static_cast<int64_t>(d) < best) {
                    best = d;
                    bx = px;
                    by = py;
                    limit = 0;
                }
            }
        }
        if (r >= limit) {
            break;
        }
    }
    if (best == INT32_MAX_VAL) {
        return false;
    }
    if (symmetrical_snap
        && unit != nullptr
        && unit->flying_height <= 0
        && !unit->building
        && unit->spawn_pathfind_speed == 0) {
        bx -= (cx < w * 250) ? 1 : 0;
        by -= (side & 1);
    }
    out_pos = Vec2i{bx, by};
    return true;
}

DeployMaskGrid PlacementSearch::landing_tiles(
    const CellMapView& map, const DeployCard& card, const DeployMaskGrid& mask_grid) noexcept {
    int32_t hw = map.width >> 1;
    int32_t hh = map.height >> 1;
    int32_t fp = placement_search_footprint(card);
    int32_t margin = card.deploy_w_tile_margin;
    DeployMaskGrid lands{};
    lands.stride = hw;
    lands.rows = hh;
    for (int32_t row = 0; row < hh; ++row) {
        int32_t sy = placement_snapped(card, row * 1000 + 500);
        for (int32_t col = 0; col < hw; ++col) {
            int32_t sx = placement_snapped(card, col * 1000 + 500);
            lands.open[row * hw + col] =
                placement_legal(map, card, mask_grid, hw, hh, fp, margin, sx, sy) ? 1u : 0u;
        }
    }
    return lands;
}

// --- Formation ---
Vec2i Formation::offset(
    int32_t index,
    int32_t primary_count,
    int32_t radius,
    int32_t width,
    int32_t side_flag,
    int32_t lane_selector,
    int32_t angle_shift,
    int32_t secondary_count,
    bool allow_reflection,
    bool lane_sequence) noexcept {
    int32_t slots = secondary_count > 0
        ? 2 * std::max(primary_count, secondary_count)
        : primary_count;
    bool special_pair = (width != 0 && secondary_count == 1);
    if (slots == 1) {
        return Vec2i{0, 0};
    }
    bool reflect = false;
    if (slots == 7) {
        if (index == 0) {
            return Vec2i{0, 0};
        }
        index -= 1;
        slots = 6;
        reflect = false;
    } else {
        int32_t reflected_lane = (slots == 2 || slots == 3) ? 1 : 2;
        reflect = (lane_selector == reflected_lane) && lane_sequence;
        int32_t extra = 0;
        switch (slots) {
            case 2: extra = 90; break;
            case 3: extra = 180; break;
            case 4: extra = 45; break;
            case 5: extra = 180; break;
            default: extra = 0; break;
        }
        angle_shift = wrap_add(angle_shift, extra);
    }
    if (slots >= 3 && width == 0) {
        int32_t sine = fixed::sine1024(fixed::div_or_zero(90, primary_count));
        int32_t denominator = fixed::div_or_zero(wrap_mul(sine, 1000), 1024);
        radius = fixed::div_or_zero(wrap_mul(radius, 577), denominator);
    }
    if (slots >= 7) {
        int32_t step = fixed::mod(wrap_mul(3, index), 7);
        radius = fixed::div_or_zero(wrap_mul(radius, step), 6);
    }
    if (special_pair) {
        if (index == 0) {
            return Vec2i{0, 0};
        }
        return Vec2i{
            reflect ? wrap_neg(width) : width,
            (side_flag & 1) != 0 ? wrap_neg(radius) : radius
        };
    }
    int32_t x_angle = 0;
    int32_t y_angle = 0;
    int32_t y_divisor = 1024;
    if (secondary_count == 0) {
        int32_t angle = wrap_add(fixed::div_or_zero(wrap_mul(360, index), slots), angle_shift);
        x_angle = wrap_add(angle, 180);
        y_angle = wrap_add(angle, 90);
        y_divisor = 1024;
    } else {
        int32_t secondary_phase = fixed::div_or_zero(fixed::div_or_zero(360, slots), 2);
        int32_t primary_phase = secondary_phase;
        if (primary_count < secondary_count) {
            primary_phase = wrap_add(primary_phase, fixed::div_or_zero(180, secondary_count) / 2);
        } else if (secondary_count < primary_count) {
            secondary_phase = wrap_add(secondary_phase, fixed::div_or_zero(180, primary_count) / 2);
        }
        int32_t shift = (primary_count == 1) ? 0 : angle_shift;
        if (primary_count == 1 && index == 0) {
            primary_phase = 90;
        }
        if (primary_count >= 2 && secondary_count == 1) {
            if (index < primary_count) {
                primary_phase = fixed::div_or_zero(90, primary_count);
            }
            shift = 0;
        }
        int32_t secondary_angle = wrap_add(
            wrap_add(secondary_phase, shift),
            fixed::div_or_zero(wrap_mul(360, index - primary_count), slots));
        int32_t primary_angle = wrap_add(
            wrap_add(primary_phase, shift),
            fixed::div_or_zero(wrap_mul(360, index), slots));
        if (index >= primary_count) {
            x_angle = wrap_add(secondary_angle, 270);
            y_angle = wrap_add(secondary_angle, 180);
        } else {
            x_angle = wrap_add(primary_angle, 90);
            y_angle = primary_angle;
        }
        y_divisor = -1024;
    }
    int32_t x = fixed::div_or_zero(wrap_mul(fixed::sine1024(x_angle), radius), 1024);
    int32_t y = fixed::div_or_zero(wrap_mul(fixed::sine1024(y_angle), radius), y_divisor);
    if (width != 0) {
        x = wrap_sub(fixed::div_or_zero(wrap_mul(index, width), slots - 1), fixed::div_or_zero(width, 2));
        y = wrap_sub(wrap_mul(radius, fixed::mod(index, 2)), fixed::div_or_zero(radius, 2));
        if ((side_flag & 1) != 0) {
            x = wrap_neg(x);
            y = wrap_neg(y);
            reflect = (lane_selector == 1);
        }
    } else if ((side_flag & 1) != 0) {
        y = wrap_neg(y);
    }
    if (reflect && allow_reflection) {
        x = wrap_neg(x);
    }
    return Vec2i{x, y};
}

// --- InitialDelay ---
InitialDelay InitialDelay::select(
    int32_t index,
    int32_t primary_count,
    int32_t deploy_time_ms,
    int32_t summon_delay_ms,
    int32_t secondary_delay_ms,
    bool first_unit_is_building,
    int32_t list_delay_ms) noexcept {
    if (deploy_time_ms < 1) {
        return InitialDelay{UNIT_START_STATE_NONE, -1};
    }
    if (list_delay_ms >= 1) {
        return InitialDelay{UNIT_START_STATE_WAITING, list_delay_ms};
    }
    if (summon_delay_ms >= 1 && first_unit_is_building) {
        return InitialDelay{UNIT_START_STATE_WAITING, summon_delay_ms};
    }
    if (index != 0 && summon_delay_ms >= 1) {
        return InitialDelay{UNIT_START_STATE_WAITING, wrap_mul(summon_delay_ms, index)};
    }
    if (secondary_delay_ms >= 1 && index >= primary_count) {
        return InitialDelay{
            UNIT_START_STATE_WAITING, wrap_mul(secondary_delay_ms, index - primary_count + 1)
        };
    }
    return InitialDelay{UNIT_START_STATE_DEPLOYING, -1};
}

// --- CardPlacement ---
bool CardPlacement::search(
    const CellMapView& map,
    const DeployCard& card,
    int32_t x,
    int32_t y,
    int32_t side,
    const MaskEntity* entities,
    int32_t entity_count,
    bool symmetrical_snap,
    Vec2i& out_pos) noexcept {
    DeployMaskGrid mask_grid = PlacementSearch::mask(map, card, side, entities, entity_count);
    return PlacementSearch::find(map, card, x, y, side, mask_grid, symmetrical_snap, out_pos);
}

Vec2i CardPlacement::list_offset(
    const DeployListed& listed,
    bool mirrored,
    int32_t side,
    int32_t x,
    int32_t width_cells,
    bool lane_mirrored_list) noexcept {
    bool bottom = (side & 1) == 0;
    bool turn_x = (lane_mirrored_list && mirrored)
        ? (x >= width_cells * 250)
        : (bottom || (mirrored && x >= width_cells * 250));
    return Vec2i{
        turn_x ? wrap_neg(listed.offset_x) : listed.offset_x,
        bottom ? wrap_neg(listed.offset_y) : listed.offset_y
    };
}

bool CardPlacement::column_interval(
    const DeployMaskGrid& mask_grid,
    int32_t x,
    int32_t side,
    int32_t height_cells,
    int32_t& out_lo,
    int32_t& out_hi) noexcept {
    int32_t col = (x / 500) >> 1;
    if (col < 0 || col >= mask_grid.stride) {
        return false;
    }
    bool odd = (side & 1) != 0;
    int32_t lo = INT32_MAX_VAL;
    int32_t hi = INT32_MIN_VAL;
    bool found = false;
    for (int32_t r = 0; r < mask_grid.rows; ++r) {
        if (mask_grid.open[r * mask_grid.stride + col] != 0) {
            lo = std::min(lo, r * 1000 + (odd ? 500 : 0));
            hi = std::max(hi, r * 1000 + (odd ? 0 : 500));
            found = true;
        }
    }
    if (odd) {
        lo -= 1;
    }
    if (!found || hi - lo >= height_cells * 250) {
        return false;
    }
    out_lo = lo;
    out_hi = hi;
    return true;
}

CardPlacementResult CardPlacement::place(
    const CellMapView& map,
    const DeployCard& card,
    int32_t x,
    int32_t y,
    int32_t side,
    const MaskEntity* entities,
    int32_t entity_count,
    bool symmetrical_snap,
    bool lane_sequence,
    bool lane_mirrored_list) noexcept {
    CardPlacementResult result{};
    int32_t code = MapCheck::check(map, card, x, y);
    if (code != MAP_CHECK_OK) {
        result.code = code;
        return result;
    }
    Vec2i placed_pt{};
    if (!search(map, card, x, y, side, entities, entity_count, symmetrical_snap, placed_pt)) {
        result.code = PLACE_NO_POSITION;
        return result;
    }
    int32_t px = placed_pt.x;
    int32_t py = placed_pt.y;
    result.code = MAP_CHECK_OK;
    result.x = px;
    result.y = py;
    if (card.is_spell()) {
        return result;
    }

    int32_t w = map.width;
    int32_t h = map.height;

    DeployCard off_buildings = card;
    off_buildings.can_place_on_buildings = false;
    off_buildings.deploy_start_y = 0;
    off_buildings.deploy_end_y = 0;

    DeployMaskGrid col_mask = PlacementSearch::mask(map, off_buildings, side, entities, entity_count);
    int32_t int_lo = 0;
    int32_t int_hi = 0;
    bool has_interval = column_interval(col_mask, px, side, h, int_lo, int_hi);
    result.has_interval = has_interval;
    result.interval_lo = int_lo;
    result.interval_hi = int_hi;

    int32_t origin_lane = deploy_lane_assignment(map, px, py, -1, 0);
    result.origin_lane = origin_lane;

    bool first_is_building = card.unit.building;
    const DeployUnitInfo& first = card.unit_at(0);
    bool tunnels = first.spawn_pathfind_speed != 0;
    int32_t groups = card.primary_count() + card.secondary_total();
    int32_t total = std::min(card.total(), MAX_PLACED_UNITS);
    result.unit_count = total;

    for (int32_t k = 0; k < total; ++k) {
        const DeployUnitInfo& unit = card.unit_at(k);
        Vec2i off{};
        if (k < groups) {
            int32_t radius = card.summon_radius != 0
                ? card.summon_radius
                : (first.spawn_radius != 0 ? first.spawn_radius : first.collision_radius);
            off = Formation::offset(
                k,
                card.count,
                radius,
                card.summon_width,
                (side & 1) == 0 ? 1 : 0,
                origin_lane,
                first.spawn_angle_shift,
                card.secondary_count,
                true,
                lane_sequence);
        } else {
            off = list_offset(
                card.listed[k - groups],
                card.list_offsets_x_mirrored,
                side,
                px,
                w,
                lane_mirrored_list);
        }
        int32_t ux = wrap_add(px, off.x);
        int32_t uy = wrap_add(py, off.y);
        if (has_interval && unit.flying_height <= 0) {
            uy = uy > int_lo ? std::min(uy, int_hi) : int_lo;
        }
        int32_t cx = std::min(std::max(ux, PLACE_CREATION_INSET), w * 500 - PLACE_CREATION_INSET);
        int32_t cy = std::min(std::max(uy, PLACE_CREATION_INSET), h * 500 - PLACE_CREATION_INSET);
        int32_t lane = deploy_lane_assignment(map, cx, cy, px, card.full_lane_deploy ? 1 : 0);
        if (lane <= 0) {
            lane = origin_lane;
        }
        PlacedUnit& pu = result.units[k];
        pu.index = k;
        pu.unit = unit;
        pu.dx = off.x;
        pu.dy = off.y;
        pu.x = cx;
        pu.y = cy;
        pu.lane = lane;
        pu.tunnels = tunnels;
        if (!tunnels) {
            int32_t list_delay = (k < groups) ? 0 : card.listed[k - groups].delay_ms;
            pu.start = InitialDelay::select(
                k,
                card.count,
                first.deploy_time_ms,
                card.summon_deploy_delay_ms,
                card.summon_deploy_delay_second_ms,
                first_is_building,
                list_delay);
        } else {
            pu.start = InitialDelay{UNIT_START_STATE_NONE, -1};
        }
    }
    return result;
}

// ============================================================================
// PART 3: battle/spawn/
// ============================================================================

namespace {

inline int32_t spawn_side_flag(const SpawnObject& source, bool two_versus_two) noexcept {
    return two_versus_two ? (source.side & 1) : source.side;
}

inline void append_after_spawn(
    AfterSpawnList& list, AfterSpawnKind kind, int32_t children) noexcept {
    for (int32_t child = 0; child < children && list.count < MAX_AFTER_SPAWN_CALLS; ++child) {
        list.calls[list.count++] = AfterSpawnCall{kind, child};
    }
}

inline int32_t spawn_toward_zero_1024(int32_t value) noexcept {
    return wrap_add(value, value < 0 ? 1023 : 0) >> 10;
}

int32_t cell_map_flags_adapter(int32_t col, int32_t row, void* ctx) noexcept {
    const auto* map = static_cast<const CellMapView*>(ctx);
    return static_cast<int32_t>(map->bits(col, row));
}

} // namespace

// --- SpawnPerform ---
int32_t SpawnPerform::location_x(
    const SpawnRow& row, const SpawnObject& source, bool two_versus_two) noexcept {
    if (row.absolute_x != 0) {
        return wrap_mul(row.absolute_x, DEPLOY_CELL_UNITS);
    }
    if (row.relative_x != 0) {
        int32_t step = spawn_side_flag(source, two_versus_two) != 0
            ? DEPLOY_CELL_UNITS
            : -DEPLOY_CELL_UNITS;
        return wrap_add(wrap_mul(row.relative_x, step), source.x);
    }
    if (row.has_x_expr) {
        return row.x_expr_value;
    }
    if (row.mirrored_x != 0) {
        return wrap_add(wrap_mul(row.mirrored_x, DEPLOY_CELL_UNITS), source.x);
    }
    return source.x;
}

int32_t SpawnPerform::location_y(
    const SpawnRow& row, const SpawnObject& source, bool two_versus_two) noexcept {
    if (row.absolute_y != 0) {
        return wrap_mul(row.absolute_y, DEPLOY_CELL_UNITS);
    }
    if (row.relative_y != 0) {
        int32_t step = spawn_side_flag(source, two_versus_two) != 0
            ? -DEPLOY_CELL_UNITS
            : DEPLOY_CELL_UNITS;
        return wrap_add(wrap_mul(row.relative_y, step), source.y);
    }
    if (row.has_y_expr) {
        return row.y_expr_value;
    }
    if (row.mirrored_y != 0) {
        int32_t step = spawn_side_flag(source, two_versus_two) != 0
            ? -DEPLOY_CELL_UNITS
            : DEPLOY_CELL_UNITS;
        return wrap_add(wrap_mul(row.mirrored_y, step), source.y);
    }
    return source.y;
}

SpawnArguments SpawnPerform::arguments(
    const SpawnRow& row,
    const SpawnObject& owner,
    const SpawnObject* instigator,
    bool has_target,
    bool two_versus_two,
    BuildingPlacementFn placement_fn,
    void* placement_ctx) noexcept {
    const SpawnObject* src = row.parent_go_as_source ? &owner : instigator;
    SpawnArguments args{};
    args.configuration =
        (row.spawn_as_clone && row.has_spawn_data_clone) ? row.spawn_data_clone : row.spawn_data;
    if (src == nullptr) {
        args.has_source = false;
        return args;
    }
    args.has_source = true;
    args.source = *src;
    int32_t x = row.to_location ? location_x(row, *src, two_versus_two) : src->x;
    int32_t y = row.to_location ? location_y(row, *src, two_versus_two) : src->y;
    if (row.validate_placement_as_building && placement_fn != nullptr) {
        Vec2i placed = placement_fn(x, y, placement_ctx);
        x = placed.x;
        y = placed.y;
    }
    int32_t action_id = (row.share_context && has_target)
        ? INVALID_ROW_INDEX
        : row.action_to_run_on_spawned_id;
    int32_t prestige = 0;
    if (row.inherit_prestige_from_parent
        && (owner.kind == SPAWN_ENTITY_KIND_CHARACTER
            || owner.kind == SPAWN_ENTITY_KIND_AREA_EFFECT)) {
        prestige = owner.prestige;
    }
    args.x = x;
    args.y = y;
    args.count = row.count;
    args.no_offset = (row.count == 1);
    args.radius = row.spawn_radius;
    args.deploy_time_ms = row.deploy_time_ms;
    args.morph = row.use_morph;
    args.const_priority = row.is_spawn_const_priority;
    args.death_spawn = row.is_death_spawn;
    args.ignore_effects = row.ignore_effects;
    args.enemy = row.is_enemy;
    args.level = row.spawn_level_index;
    args.use_deploy = row.use_deploy;
    args.action_id = action_id;
    args.spawn_pushback = row.spawn_pushback;
    args.prestige = prestige;
    return args;
}

AfterSpawnList SpawnPerform::after_spawn(
    const SpawnRow& row,
    const SpawnObject* source,
    bool has_target,
    bool champion,
    int32_t children) noexcept {
    AfterSpawnList list{};
    if (children <= 0) {
        return list;
    }
    if (has_target && row.share_context && row.action_to_run_on_spawned_id != INVALID_ROW_INDEX) {
        append_after_spawn(list, AfterSpawnKind::SCHEDULE, children);
    }
    if (source != nullptr
        && row.add_to_source_group
        && source->kind == SPAWN_ENTITY_KIND_CHARACTER
        && source->is_character) {
        append_after_spawn(list, AfterSpawnKind::GROUP_LINK, children);
    }
    if (champion) {
        append_after_spawn(list, AfterSpawnKind::CHAMPION, children);
    }
    if (row.spawn_as_clone) {
        append_after_spawn(list, AfterSpawnKind::CLONE, children);
    }
    return list;
}

// --- SpawnPassable ---
bool SpawnPassable::passable(
    const CellMapView& map, int32_t x, int32_t y, int32_t collision_radius) noexcept {
    return passable(
        map.width,
        map.height,
        &cell_map_flags_adapter,
        const_cast<CellMapView*>(&map),
        x,
        y,
        collision_radius);
}

bool SpawnPassable::passable(
    int32_t width,
    int32_t height,
    CellFlagsFn cell_fn,
    void* ctx,
    int32_t x,
    int32_t y,
    int32_t collision_radius) noexcept {
    int32_t r = collision_radius < 1 ? collision_radius : 1;
    int32_t low_x = wrap_sub(x, r);
    int32_t low_y = wrap_sub(y, r);
    if (low_x < 0 || low_y < 0) {
        return false;
    }
    int32_t high_x = wrap_add(r, x);
    if (high_x >= wrap_mul(width, DEPLOY_CELL_UNITS)) {
        return false;
    }
    int32_t high_y = wrap_add(r, y);
    if (high_y >= wrap_mul(height, DEPLOY_CELL_UNITS)) {
        return false;
    }
    int32_t first_col = fixed::div(low_x, DEPLOY_CELL_UNITS);
    int32_t last_col = fixed::div(wrap_sub(high_x, 1), DEPLOY_CELL_UNITS);
    if (first_col > last_col) {
        return true;
    }
    int32_t first_row = fixed::div(low_y, DEPLOY_CELL_UNITS);
    int32_t last_row = fixed::div(wrap_sub(high_y, 1), DEPLOY_CELL_UNITS);
    if (first_row > last_row) {
        return true;
    }
    for (int32_t col = first_col; col <= last_col; ++col) {
        for (int32_t row = first_row; row <= last_row; ++row) {
            if (width <= col || height <= row) {
                return false;
            }
            if ((cell_fn(col, row, ctx) & static_cast<int32_t>(DEPLOY_WATER_BIT)) != 0) {
                return false;
            }
        }
    }
    return true;
}

// --- SpawnPlacement ---
Vec2i SpawnPlacement::ring(
    int32_t x,
    int32_t y,
    int32_t index,
    int32_t count,
    int32_t total,
    int32_t turn,
    int32_t radius) noexcept {
    int32_t angle = wrap_add(fixed::div_or_zero(wrap_mul(count - 1 - index, 360), total), turn);
    int32_t ox = spawn_toward_zero_1024(wrap_mul(fixed::sine1024(wrap_add(angle, 90)), radius));
    int32_t oy = spawn_toward_zero_1024(wrap_mul(fixed::sine1024(angle), radius));
    return Vec2i{wrap_add(ox, x), wrap_add(oy, y)};
}

Vec2i SpawnPlacement::mirrored(
    Vec2i at, int32_t x, int32_t y, int32_t lane, int32_t team) noexcept {
    int32_t ox = wrap_sub(at.x, x);
    int32_t oy = wrap_sub(at.y, y);
    if (team != 0) {
        oy = wrap_neg(oy);
    }
    if (lane == 1) {
        ox = wrap_neg(ox);
    }
    return Vec2i{wrap_add(ox, x), wrap_add(oy, y)};
}

bool SpawnPlacement::position(
    int32_t x,
    int32_t y,
    int32_t index,
    int32_t count,
    bool no_offset,
    int32_t radius,
    int32_t turn,
    int32_t reach,
    int32_t team,
    int32_t arena_width,
    SpawnPassableFn passable_fn,
    void* passable_ctx,
    Vec2i& out_pos) noexcept {
    if (radius != 0) {
        out_pos = ring(x, y, index, count, count, turn, radius);
        return true;
    }
    if (!no_offset && reach == SPAWN_NO_REACH) {
        return false;
    }
    int32_t half = arena_width >> 1;
    static constexpr int32_t kTurns[4] = {0, 90, 180, 270};
    for (int32_t t = 0; t < 4; ++t) {
        Vec2i offset{0, no_offset ? 0 : reach};
        fixed::rotate1024(offset, kTurns[t]);
        if (x > half) {
            offset.x = wrap_neg(offset.x);
        }
        if (team == 1) {
            offset.y = wrap_neg(offset.y);
        }
        int32_t px = wrap_add(offset.x, x);
        int32_t py = wrap_add(offset.y, y);
        if (passable_fn != nullptr && passable_fn(px, py, passable_ctx)) {
            out_pos = Vec2i{px, py};
            return true;
        }
    }
    out_pos = Vec2i{wrap_add(x, 1), y};
    return true;
}

bool SpawnPlacement::position(
    int32_t x,
    int32_t y,
    int32_t index,
    int32_t count,
    bool no_offset,
    int32_t radius,
    SpawnPassableFn passable_fn,
    void* passable_ctx,
    Vec2i& out_pos) noexcept {
    return position(
        x, y, index, count, no_offset, radius, 0, SPAWN_NO_REACH, 0, 0, passable_fn, passable_ctx, out_pos);
}

// --- SpawnAreaEffectSpec & SpawnCharactersSpec ---
bool SpawnAreaEffectSpec::resolve_source(
    const SpawnObject& owner,
    const SpawnObject* instigator,
    SpawnObject& out_source) const noexcept {
    if (parent_go_as_source) {
        out_source = owner;
        return true;
    }
    if (instigator != nullptr) {
        out_source = *instigator;
        return true;
    }
    return false;
}

bool SpawnCharactersSpec::execute(
    const SpawnObject& owner,
    const SpawnObject* instigator,
    const SpawnHostCallbacks& host) const noexcept {
    struct PlacementExBridge {
        const SpawnHostCallbacks* host;
        const SpawnObject* owner;
        const DeployUnitInfo* child;
    };
    const DeployUnitInfo& child_cfg =
        (spawn.spawn_as_clone && spawn.has_spawn_data_clone) ? spawn.spawn_data_clone : spawn.spawn_data;
    PlacementExBridge bridge{&host, &owner, &child_cfg};
    BuildingPlacementFn bp = nullptr;
    void* bp_ctx = host.ctx;
    if (spawn.validate_placement_as_building) {
        if (host.building_placement_ex != nullptr) {
            bp = [](int32_t x, int32_t y, void* ctx) noexcept -> Vec2i {
                const auto* b = static_cast<const PlacementExBridge*>(ctx);
                return b->host->building_placement_ex(b->host->ctx, x, y, *b->owner, *b->child);
            };
            bp_ctx = &bridge;
        } else {
            bp = host.building_placement;
        }
    }
    SpawnArguments args = SpawnPerform::arguments(spawn, owner, instigator, false, false, bp, bp_ctx);
    if (!args.has_source) {
        return false;
    }
    bool champion = args.configuration.champion;
    AfterSpawnList check = SpawnPerform::after_spawn(
        spawn, &args.source, false, champion, std::max(args.count, 0));
    for (int32_t i = 0; i < check.count; ++i) {
        if (check.calls[i].kind != AfterSpawnKind::GROUP_LINK
            && check.calls[i].kind != AfterSpawnKind::CHAMPION) {
            return false;
        }
    }
    if (host.spawn_characters == nullptr) {
        return false;
    }
    int32_t child_ids[MAX_PLACED_UNITS] = {};
    int32_t spawned_count = host.spawn_characters(host.ctx, args, child_ids, MAX_PLACED_UNITS);
    AfterSpawnList after = SpawnPerform::after_spawn(
        spawn, &args.source, false, champion, spawned_count);
    for (int32_t i = 0; i < after.count; ++i) {
        int32_t child_id = child_ids[after.calls[i].child];
        if (after.calls[i].kind == AfterSpawnKind::GROUP_LINK) {
            if (host.link_into_group != nullptr) {
                host.link_into_group(host.ctx, args.source.entity_id, child_id);
            }
        } else if (after.calls[i].kind == AfterSpawnKind::CHAMPION) {
            if (host.hand_over_champion != nullptr) {
                host.hand_over_champion(host.ctx, args.source.entity_id, child_id);
            }
        }
    }
    return true;
}

// ============================================================================
// PART 4: PlayerCommandTracker
// ============================================================================

PlayerRefusal PlayerCommandTracker::play_refusal(int32_t gate_code) noexcept {
    switch (gate_code) {
        case MATCH_GATE_OVER: return PlayerRefusal::MATCH_OVER;
        case MATCH_GATE_KING_DEAD: return PlayerRefusal::KING_DEAD;
        case MATCH_GATE_NOT_IN_HAND: return PlayerRefusal::NOT_IN_HAND;
        case MATCH_GATE_START_COOLDOWN: return PlayerRefusal::START_COOLDOWN;
        case MATCH_GATE_NOT_ENOUGH_ELIXIR: return PlayerRefusal::NOT_ENOUGH_ELIXIR;
        default: return PlayerRefusal::NONE;
    }
}

PromiseStanding PlayerCommandTracker::standing(
    const GivenCommand& cmd, int32_t current_tick) const noexcept {
    if (cmd.run_tick >= current_tick) {
        return PromiseStanding::WAITING;
    }
    if (cmd.kind == PlayerCommandKind::ABILITY) {
        return PromiseStanding::RELEASED;
    }
    if (!cmd.has_run) {
        return PromiseStanding::WAITING;
    }
    if (cmd.placed) {
        return PromiseStanding::RELEASED;
    }
    if (current_tick <= cmd.expires_tick - PLAYER_CMD_DROP_WINDOW) {
        return PromiseStanding::KEPT;
    }
    return current_tick <= cmd.expires_tick + PLAYER_CMD_DROP_WINDOW
        ? PromiseStanding::DROPPING
        : PromiseStanding::RELEASED;
}

void PlayerCommandTracker::promised_split(
    int32_t side, int32_t current_tick, int32_t& out_sure, int32_t& out_dropping) const noexcept {
    int32_t sure = 0;
    int32_t dropping = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (commands[i].side != side) {
            continue;
        }
        switch (standing(commands[i], current_tick)) {
            case PromiseStanding::WAITING:
            case PromiseStanding::KEPT:
                sure += commands[i].cost;
                break;
            case PromiseStanding::DROPPING:
                dropping += commands[i].cost;
                break;
            case PromiseStanding::RELEASED:
                break;
        }
    }
    out_sure = sure;
    out_dropping = dropping;
}

int32_t PlayerCommandTracker::promised(int32_t side, int32_t current_tick) const noexcept {
    int32_t sure = 0;
    int32_t dropping = 0;
    promised_split(side, current_tick, sure, dropping);
    return sure + dropping;
}

bool PlayerCommandTracker::is_pending(
    int32_t side, int32_t deck_index, int32_t current_tick) const noexcept {
    for (int32_t i = 0; i < count; ++i) {
        if (commands[i].side == side
            && commands[i].kind != PlayerCommandKind::ABILITY
            && commands[i].deck_index == deck_index
            && standing(commands[i], current_tick) == PromiseStanding::WAITING) {
            return true;
        }
    }
    return false;
}

bool PlayerCommandTracker::record(const GivenCommand& cmd) noexcept {
    if (count >= MAX_COMMANDS_QUEUE) {
        return false;
    }
    commands[count++] = cmd;
    return true;
}

bool PlayerCommandTracker::mark_run(
    int32_t command_id, bool was_placed, const EvolutionItem& evo) noexcept {
    for (int32_t i = 0; i < count; ++i) {
        if (commands[i].command_id == command_id) {
            commands[i].has_run = true;
            commands[i].placed = was_placed;
            commands[i].played_evo = evo;
            return true;
        }
    }
    return false;
}

bool PlayerCommandTracker::withdraw(int32_t command_id) noexcept {
    for (int32_t i = 0; i < count; ++i) {
        if (commands[i].command_id == command_id) {
            for (int32_t j = i; j + 1 < count; ++j) {
                commands[j] = commands[j + 1];
            }
            --count;
            return true;
        }
    }
    return false;
}

} // namespace crsim
