// Ported from crforge core/src/main/java/org/crforge/core/battle/data/{GameTables,GameTable,GameRow,RowReader,BattleRecords,UnitRecords,CardRecords,BuffRecords,ProjectileRecords,AreaEffectRecords,FilterRecords,DamageTypeRecords,DamageTypeRow,HealTypeRecords,ActionRows}.java,
// pathfinding/combat/RarityTable.java, battle/match/SpellVariant.java, battle/deploy/DeployCard.java, battle/unit/AttackSequence.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/data_tables.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace crsim {

namespace {

uint32_t fnv1a_bytes(const uint8_t* data, size_t len) noexcept {
    uint32_t h = 0x811c9dc5u;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 0x01000193u;
    }
    return h;
}

template <typename T>
void read_section_vec(
    const uint8_t* base,
    size_t total_size,
    const SectionEntry& sec,
    std::vector<T>& out) {
    if (sec.elem_size != sizeof(T)) {
        throw std::runtime_error(
            "CRTB section " + std::to_string(sec.section_id)
            + " elem_size mismatch: file=" + std::to_string(sec.elem_size)
            + " expected=" + std::to_string(sizeof(T)));
    }
    uint64_t byte_len = static_cast<uint64_t>(sec.elem_count) * static_cast<uint64_t>(sec.elem_size);
    if (static_cast<uint64_t>(sec.byte_offset) + byte_len > static_cast<uint64_t>(total_size)) {
        throw std::runtime_error(
            "CRTB section " + std::to_string(sec.section_id) + " exceeds file bounds");
    }
    out.resize(sec.elem_count);
    if (byte_len > 0) {
        std::memcpy(out.data(), base + sec.byte_offset, static_cast<size_t>(byte_len));
    }
}

template <typename T>
void read_section_singleton(
    const uint8_t* base,
    size_t total_size,
    const SectionEntry& sec,
    T& out) {
    if (sec.elem_size != sizeof(T) || sec.elem_count != 1) {
        throw std::runtime_error(
            "CRTB singleton section " + std::to_string(sec.section_id)
            + " mismatch: elem_size=" + std::to_string(sec.elem_size)
            + " expected=" + std::to_string(sizeof(T))
            + " count=" + std::to_string(sec.elem_count));
    }
    if (static_cast<uint64_t>(sec.byte_offset) + sizeof(T) > static_cast<uint64_t>(total_size)) {
        throw std::runtime_error(
            "CRTB singleton section " + std::to_string(sec.section_id) + " exceeds file bounds");
    }
    std::memcpy(&out, base + sec.byte_offset, sizeof(T));
}

int32_t find_in_map(const std::unordered_map<std::string_view, int32_t>& m, std::string_view key) noexcept {
    auto it = m.find(key);
    return it != m.end() ? it->second : INVALID_ROW_INDEX;
}

} // namespace

// ============================================================================
// Binary Loader
// ============================================================================

GameTables GameTables::load_binary(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open CRTB table file: " + path);
    }
    std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(BinaryHeader))) {
        throw std::runtime_error("CRTB file too small: " + path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed to read CRTB table file: " + path);
    }
    return load_binary_bytes(buf.data(), buf.size());
}

GameTables GameTables::load_binary_bytes(const uint8_t* data, size_t size) {
    if (data == nullptr || size < sizeof(BinaryHeader)) {
        throw std::runtime_error("CRTB buffer too small for header");
    }
    BinaryHeader hdr{};
    std::memcpy(&hdr, data, sizeof(BinaryHeader));
    if (std::memcmp(hdr.magic, CRTB_MAGIC, 4) != 0) {
        throw std::runtime_error("Invalid CRTB magic header");
    }
    if (hdr.schema_version != CRTB_SCHEMA_VERSION) {
        throw std::runtime_error(
            "Unsupported CRTB schema version: " + std::to_string(hdr.schema_version));
    }
    if (hdr.total_file_bytes != size) {
        throw std::runtime_error(
            "CRTB size mismatch: header=" + std::to_string(hdr.total_file_bytes)
            + " actual=" + std::to_string(size));
    }
    uint32_t actual_crc = fnv1a_bytes(data + sizeof(BinaryHeader), size - sizeof(BinaryHeader));
    if (actual_crc != hdr.checksum_fnv1a) {
        throw std::runtime_error("CRTB payload checksum mismatch");
    }
    uint64_t dir_bytes = static_cast<uint64_t>(hdr.section_count) * sizeof(SectionEntry);
    if (sizeof(BinaryHeader) + dir_bytes > size) {
        throw std::runtime_error("CRTB section directory exceeds file size");
    }

    GameTables t{};
    t.schema_version = hdr.schema_version;
    t.flags = hdr.flags;
    t.version_str_id = static_cast<StringId>(hdr.version_str_id);
    t.content_sha_str_id = static_cast<StringId>(hdr.content_sha_str_id);
    t.character_count = static_cast<int32_t>(hdr.character_count);
    t.building_count = static_cast<int32_t>(hdr.building_count);

    for (uint32_t i = 0; i < hdr.section_count; ++i) {
        SectionEntry sec{};
        std::memcpy(&sec, data + sizeof(BinaryHeader) + i * sizeof(SectionEntry), sizeof(SectionEntry));
        switch (static_cast<TableSectionId>(sec.section_id)) {
            case SEC_STRING_BLOB:         read_section_vec(data, size, sec, t.string_blob); break;
            case SEC_STRING_OFFSETS:      read_section_vec(data, size, sec, t.string_offsets); break;
            case SEC_INT_POOL:            read_section_vec(data, size, sec, t.int_pool); break;
            case SEC_ID_POOL:             read_section_vec(data, size, sec, t.id_pool); break;
            case SEC_EXPRESSIONS:         read_section_vec(data, size, sec, t.expressions); break;
            case SEC_GAME_TAGS:           read_section_vec(data, size, sec, t.game_tags); break;
            case SEC_ENTITY_FLAGS:        read_section_singleton(data, size, sec, t.entity_flags); break;
            case SEC_VARIABLES:           read_section_vec(data, size, sec, t.variables); break;
            case SEC_RARITIES:            read_section_vec(data, size, sec, t.rarities); break;
            case SEC_SUPPORT_RARITIES:    read_section_vec(data, size, sec, t.support_rarities); break;
            case SEC_EXP_LEVELS:          read_section_vec(data, size, sec, t.exp_levels); break;
            case SEC_GLOBALS:             read_section_vec(data, size, sec, t.globals); break;
            case SEC_GLOBAL_CONFIG:       read_section_singleton(data, size, sec, t.global_config); break;
            case SEC_SHAPES:              read_section_vec(data, size, sec, t.shapes); break;
            case SEC_DAMAGE_TYPES:        read_section_vec(data, size, sec, t.damage_types); break;
            case SEC_HEAL_TYPES:          read_section_vec(data, size, sec, t.heal_types); break;
            case SEC_FILTERS:             read_section_vec(data, size, sec, t.filters); break;
            case SEC_TARGET_RESOLVERS:    read_section_vec(data, size, sec, t.target_resolvers); break;
            case SEC_BUFFS:               read_section_vec(data, size, sec, t.buffs); break;
            case SEC_PROJECTILES:         read_section_vec(data, size, sec, t.projectiles); break;
            case SEC_AREA_EFFECTS:        read_section_vec(data, size, sec, t.area_effects); break;
            case SEC_ABILITIES:           read_section_vec(data, size, sec, t.abilities); break;
            case SEC_ATTACK_SEQ_ENTRIES:  read_section_vec(data, size, sec, t.attack_sequence_entries); break;
            case SEC_UNITS:               read_section_vec(data, size, sec, t.units); break;
            case SEC_CARD_LISTED_UNITS:   read_section_vec(data, size, sec, t.card_listed_units); break;
            case SEC_VARIANT_OPTIONS:     read_section_vec(data, size, sec, t.variant_options); break;
            case SEC_CARDS:               read_section_vec(data, size, sec, t.cards); break;
            case SEC_CARD_GROUPS:         read_section_vec(data, size, sec, t.card_groups); break;
            case SEC_TIMELINES:           read_section_vec(data, size, sec, t.timelines); break;
            case SEC_GAME_MODES:          read_section_vec(data, size, sec, t.game_modes); break;
            case SEC_LOCATIONS:           read_section_vec(data, size, sec, t.locations); break;
            case SEC_ARENAS:              read_section_vec(data, size, sec, t.arenas); break;
            case SEC_SPAWN_GROUPS:        read_section_vec(data, size, sec, t.spawn_groups); break;
            case SEC_SPAWN_GROUP_OBJECTS: read_section_vec(data, size, sec, t.spawn_group_objects); break;
            case SEC_SUPPORT_CARDS:       read_section_vec(data, size, sec, t.support_cards); break;
            case SEC_ACTION_FIELDS:       read_section_vec(data, size, sec, t.action_fields); break;
            case SEC_ACTIONS:             read_section_vec(data, size, sec, t.actions); break;
            default:
                throw std::runtime_error(
                    "Unknown CRTB section_id: " + std::to_string(sec.section_id));
        }
    }

    if (static_cast<size_t>(t.character_count + t.building_count) != t.units.size()) {
        throw std::runtime_error("CRTB character_count + building_count != units.size()");
    }

    t.build_indices();
    return t;
}

// ============================================================================
// Startup Lookup Index Construction
// ============================================================================

void GameTables::build_indices() {
    auto index_rows = [this](const auto& vec, std::unordered_map<std::string_view, int32_t>& out) {
        out.clear();
        out.reserve(vec.size());
        for (size_t i = 0; i < vec.size(); ++i) {
            std::string_view n = str(vec[i].name);
            if (!n.empty()) {
                out.emplace(n, static_cast<int32_t>(i));
            }
        }
    };

    index_rows(units, unit_by_name);
    unit_by_global_id.clear();
    unit_by_global_id.reserve(units.size());
    for (size_t i = 0; i < units.size(); ++i) {
        unit_by_global_id.emplace(units[i].global_id, static_cast<int32_t>(i));
    }

    index_rows(cards, card_by_name);
    card_by_replay_id.clear();
    card_by_replay_id.reserve(cards.size());
    for (size_t i = 0; i < cards.size(); ++i) {
        card_by_replay_id.emplace(cards[i].replay_data_id(), static_cast<int32_t>(i));
    }

    index_rows(projectiles, projectile_by_name);
    index_rows(buffs, buff_by_name);
    index_rows(area_effects, area_effect_by_name);
    index_rows(abilities, ability_by_name);
    index_rows(filters, filter_by_name);
    index_rows(shapes, shape_by_name);

    damage_type_by_name.clear();
    damage_type_by_name.reserve(damage_types.size());
    for (size_t i = 0; i < damage_types.size(); ++i) {
        if (!damage_types[i].is_inline) {
            std::string_view n = str(damage_types[i].name);
            if (!n.empty()) {
                damage_type_by_name.emplace(n, static_cast<int32_t>(i));
            }
        }
    }

    index_rows(target_resolvers, target_resolver_by_name);
    index_rows(actions, action_by_name);
    index_rows(variables, variable_by_name);
    index_rows(game_tags, game_tag_by_name);
    index_rows(rarities, rarity_by_name);
    index_rows(support_rarities, support_rarity_by_name);
    index_rows(game_modes, game_mode_by_name);
    index_rows(timelines, timeline_by_name);
    index_rows(card_groups, card_group_by_name);
    index_rows(locations, location_by_name);
    index_rows(arenas, arena_by_name);
    index_rows(spawn_groups, spawn_group_by_name);
    index_rows(support_cards, support_card_by_name);
    index_rows(globals, global_by_name);
}

// ============================================================================
// Startup Name / ID Lookups
// ============================================================================

int32_t GameTables::find_unit_by_name(std::string_view name) const noexcept {
    return find_in_map(unit_by_name, name);
}
int32_t GameTables::find_character_by_name(std::string_view name) const noexcept {
    int32_t id = find_in_map(unit_by_name, name);
    return (id >= 0 && id < character_count) ? id : INVALID_ROW_INDEX;
}
int32_t GameTables::find_building_by_name(std::string_view name) const noexcept {
    int32_t id = find_in_map(unit_by_name, name);
    return (id >= character_count && id < static_cast<int32_t>(units.size())) ? id : INVALID_ROW_INDEX;
}
int32_t GameTables::find_unit_by_global_id(int32_t global_id) const noexcept {
    auto it = unit_by_global_id.find(global_id);
    return it != unit_by_global_id.end() ? it->second : INVALID_ROW_INDEX;
}
int32_t GameTables::find_card_by_name(std::string_view name) const noexcept {
    return find_in_map(card_by_name, name);
}
int32_t GameTables::find_card_by_replay_id(int32_t replay_id) const noexcept {
    auto it = card_by_replay_id.find(replay_id);
    return it != card_by_replay_id.end() ? it->second : INVALID_ROW_INDEX;
}
int32_t GameTables::find_projectile_by_name(std::string_view name) const noexcept {
    return find_in_map(projectile_by_name, name);
}
int32_t GameTables::find_buff_by_name(std::string_view name) const noexcept {
    return find_in_map(buff_by_name, name);
}
int32_t GameTables::find_area_effect_by_name(std::string_view name) const noexcept {
    return find_in_map(area_effect_by_name, name);
}
int32_t GameTables::find_ability_by_name(std::string_view name) const noexcept {
    return find_in_map(ability_by_name, name);
}
int32_t GameTables::find_filter_by_name(std::string_view name) const noexcept {
    return find_in_map(filter_by_name, name);
}
int32_t GameTables::find_shape_by_name(std::string_view name) const noexcept {
    return find_in_map(shape_by_name, name);
}
int32_t GameTables::find_damage_type_by_name(std::string_view name) const noexcept {
    return find_in_map(damage_type_by_name, name);
}
int32_t GameTables::find_target_resolver_by_name(std::string_view name) const noexcept {
    return find_in_map(target_resolver_by_name, name);
}
int32_t GameTables::find_action_by_name(std::string_view name) const noexcept {
    return find_in_map(action_by_name, name);
}
int32_t GameTables::find_variable_by_name(std::string_view name) const noexcept {
    return find_in_map(variable_by_name, name);
}
int32_t GameTables::find_game_tag_by_name(std::string_view name) const noexcept {
    return find_in_map(game_tag_by_name, name);
}
int32_t GameTables::find_rarity_by_name(std::string_view name) const noexcept {
    return find_in_map(rarity_by_name, name);
}
int32_t GameTables::find_support_rarity_by_name(std::string_view name) const noexcept {
    return find_in_map(support_rarity_by_name, name);
}
int32_t GameTables::find_game_mode_by_name(std::string_view name) const noexcept {
    return find_in_map(game_mode_by_name, name);
}
int32_t GameTables::find_timeline_by_name(std::string_view name) const noexcept {
    return find_in_map(timeline_by_name, name);
}
int32_t GameTables::find_card_group_by_name(std::string_view name) const noexcept {
    return find_in_map(card_group_by_name, name);
}
int32_t GameTables::find_location_by_name(std::string_view name) const noexcept {
    return find_in_map(location_by_name, name);
}
int32_t GameTables::find_arena_by_name(std::string_view name) const noexcept {
    return find_in_map(arena_by_name, name);
}
int32_t GameTables::find_spawn_group_by_name(std::string_view name) const noexcept {
    return find_in_map(spawn_group_by_name, name);
}
int32_t GameTables::find_support_card_by_name(std::string_view name) const noexcept {
    return find_in_map(support_card_by_name, name);
}
int32_t GameTables::find_global_by_name(std::string_view name) const noexcept {
    return find_in_map(global_by_name, name);
}

// ============================================================================
// Hot-Path Zero-Allocation Pure Helpers
// ============================================================================

int32_t GameTables::rarity_multiplier(int32_t rarity_id, int32_t step_index) const noexcept {
    if (step_index < 0) return 100;
    if (rarity_id >= 0 && static_cast<size_t>(rarity_id) < rarities.size()) {
        const Slice& s = rarities[static_cast<size_t>(rarity_id)].power_level_multiplier;
        if (step_index < s.count) {
            return int_pool[static_cast<size_t>(s.offset + step_index)];
        }
    }
    int32_t multiplier = 100;
    for (int32_t i = 0; i <= step_index; ++i) {
        multiplier = wrap_add(multiplier, fixed::div(multiplier, 10));
    }
    return multiplier;
}

int32_t GameTables::card_form_row(int32_t card_id, int32_t form) const noexcept {
    if (card_id < 0 || static_cast<size_t>(card_id) >= cards.size()) {
        return INVALID_ROW_INDEX;
    }
    if (form == CARD_FORM_BASIC) {
        return card_id;
    }
    const CardRow& card = cards[static_cast<size_t>(card_id)];
    const int32_t* evos = ids_ptr(card.evolved_spell_card_ids);
    for (int32_t i = 0; i < card.evolved_spell_card_ids.count; ++i) {
        int32_t cid = evos[i];
        if (cid >= 0 && static_cast<size_t>(cid) < cards.size()
            && cards[static_cast<size_t>(cid)].form == form) {
            return cid;
        }
    }
    return card_id;
}

int32_t GameTables::variant_pick(
    int32_t card_id, int32_t free_elixir, int32_t full_bar_ms, int32_t max_mana) const noexcept {
    if (card_id < 0 || static_cast<size_t>(card_id) >= cards.size()) {
        return 0;
    }
    const CardRow& card = cards[static_cast<size_t>(card_id)];
    int32_t count = card.variant_options.count;
    if (count <= 1) return 0;

    int32_t cap = wrap_mul(max_mana, MATCH_ELIXIR_SCALE);
    int32_t free_hundredths = free_elixir <= 0 ? 0 : fixed::div(std::min(free_elixir, cap), 100);
    int32_t free_scaled = wrap_mul(free_hundredths, 100);
    int32_t ms_per_elixir = max_mana != 0 ? fixed::div(full_bar_ms, max_mana) : 0;

    for (int32_t i = 0; i < count - 1; ++i) {
        const SpellVariantOption& opt =
            variant_options[static_cast<size_t>(card.variant_options.offset + i)];
        int32_t mana = free_scaled;
        if (card.use_projected_time_summon && ms_per_elixir != 0 && opt.precast_pending_time_ms >= 1) {
            mana = wrap_add(mana, fixed::div(opt.precast_pending_time_ms, ms_per_elixir));
        }
        if (mana >= opt.trigger) {
            return i;
        }
    }
    return count - 1;
}

int32_t GameTables::attack_seq_window_at(int32_t unit_id, int32_t attack_timer_ms) const noexcept {
    if (unit_id < 0 || static_cast<size_t>(unit_id) >= units.size()) return 0;
    const UnitRow& u = units[static_cast<size_t>(unit_id)];
    int32_t order_len = u.attack_sequence_order.count;
    if (order_len <= 0) return 0;
    const int32_t* order = ints_ptr(u.attack_sequence_order);
    int32_t left = attack_timer_ms;
    for (int32_t idx = 0; idx < order_len; ++idx) {
        int32_t entry_idx = order[idx];
        const AttackSequenceEntryRow& entry =
            attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + entry_idx)];
        left = wrap_sub(left, entry.variable_damage_time);
        if (left < 0) {
            return idx;
        }
    }
    return order_len - 1;
}

int32_t GameTables::card_unit_at(int32_t card_id, int32_t index) const noexcept {
    if (card_id < 0 || static_cast<size_t>(card_id) >= cards.size()) return INVALID_ROW_INDEX;
    const CardRow& c = cards[static_cast<size_t>(card_id)];
    int32_t list_index = index - c.primary_count() - c.secondary_total();
    if (list_index >= 0 && list_index < c.listed_units.count) {
        return card_listed_units[static_cast<size_t>(c.listed_units.offset + list_index)].unit_id;
    }
    return (index < c.count || c.secondary_unit_id == INVALID_ROW_INDEX)
               ? c.unit_id
               : c.secondary_unit_id;
}

int32_t GameTables::timeline_section_flag(int32_t timeline_id, int32_t section) const noexcept {
    if (timeline_id < 0 || static_cast<size_t>(timeline_id) >= timelines.size()) return 0;
    const Slice& s = timelines[static_cast<size_t>(timeline_id)].section_flags;
    if (section < 0 || section >= s.count) return 0;
    return int_pool[static_cast<size_t>(s.offset + section)];
}

// ============================================================================
// Flat POD ActionField O(log F) Lookup
// ============================================================================

const ActionField* GameTables::find_action_field(int32_t action_id, uint32_t key_hash) const noexcept {
    if (action_id < 0 || static_cast<size_t>(action_id) >= actions.size()) {
        return nullptr;
    }
    const Slice& s = actions[static_cast<size_t>(action_id)].fields;
    if (s.count <= 0) {
        return nullptr;
    }
    const ActionField* base = action_fields.data() + s.offset;
    int32_t lo = 0;
    int32_t hi = s.count - 1;
    while (lo <= hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        uint32_t h = base[mid].key_hash;
        if (h == key_hash) {
            return &base[mid];
        }
        if (h < key_hash) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return nullptr;
}

int32_t GameTables::action_field_int(int32_t action_id, uint32_t key_hash, int32_t fallback) const noexcept {
    const ActionField* f = find_action_field(action_id, key_hash);
    if (f == nullptr) return fallback;
    if (f->type == AFT_INT || f->type == AFT_BOOL) return f->val_a;
    if (f->type == AFT_EXPR && f->val_a >= 0
        && static_cast<size_t>(f->val_a) < expressions.size()
        && expressions[static_cast<size_t>(f->val_a)].is_const) {
        return expressions[static_cast<size_t>(f->val_a)].const_value;
    }
    return fallback;
}

bool GameTables::action_field_bool(int32_t action_id, uint32_t key_hash, bool fallback) const noexcept {
    const ActionField* f = find_action_field(action_id, key_hash);
    if (f == nullptr) return fallback;
    if (f->type == AFT_BOOL || f->type == AFT_INT) return f->val_a != 0;
    return fallback;
}

int32_t GameTables::action_field_ref(int32_t action_id, uint32_t key_hash) const noexcept {
    const ActionField* f = find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    switch (f->type) {
        case AFT_ACTION_REF:
        case AFT_EXPR:
        case AFT_DAMAGE_TYPE:
        case AFT_HEAL_TYPE:
        case AFT_BUFF_REF:
        case AFT_FILTER_REF:
        case AFT_SHAPE_REF:
        case AFT_RESOLVER_REF:
        case AFT_UNIT_REF:
        case AFT_PROJ_REF:
        case AFT_AOE_REF:
        case AFT_VAR_REF:
        case AFT_CARD_GROUP:
            return f->val_a;
        default:
            return INVALID_ROW_INDEX;
    }
}

} // namespace crsim
