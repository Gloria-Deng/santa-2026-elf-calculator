#include "gpu_iface.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace santa_native {

using Value = std::uint64_t;
using Clock = std::chrono::steady_clock;

struct Op {
    char kind = '+';
    int a = 0;
    int b = 0;
    int destination = 0;
};

using Program = std::vector<Op>;

struct Puzzle {
    std::string id;
    std::vector<Value> starts;
    std::vector<Value> targets;
    Value limit = 0;
    int registers = 48;
};

struct Recipe {
    char op = 0;
    Value left = 0;
    Value right = 0;
};

struct Graph {
    std::unordered_map<Value, Recipe> recipes;
};

struct AffineCandidate {
    char form = 'm';
    Value target = 0;
    Value hub = 0;
    Value q = 0;
    Value residue = 0;
    Value product = 0;
    int sign = 1;
    double score = 0.0;
    Value hub2 = 0;
    Value q2 = 0;
    Value product2 = 0;
    char residue_op = 0;
    Value hub3 = 0;
    Value q3 = 0;
    char residue_op2 = 0;
    char target_op = 0;
};

struct EngineOptions {
    std::string puzzles_csv;
    std::string best_csv;
    std::string out_csv;
    std::string pids;
    std::uint64_t seconds = 0;
    std::uint64_t iterations = 0;
    std::uint64_t seed = 20261223;
    std::size_t candidate_capacity = 250000;
    int jump_width = 4;
    int proposals_per_basin = 80;
    int schedule_trials = 24;
    bool use_cuda = true;
    bool use_cone = true;
};

struct SearchState {
    Program current;
    Program best;
    double temperature = 1.25;
    std::uint64_t iterations = 0;
    bool active = true;
};

static std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

static std::vector<std::string> csv_fields(const std::string& line) {
    std::vector<std::string> result;
    std::string current;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                current.push_back('"');
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (c == ',' && !quoted) {
            result.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    result.push_back(current);
    return result;
}

static Value parse_value(std::string_view text) {
    text.remove_prefix(std::min(text.find_first_not_of(" \t\r\n"), text.size()));
    Value result = 0;
    const auto* first = text.data();
    const auto* last = text.data() + text.size();
    const auto parsed = std::from_chars(first, last, result);
    if (parsed.ec != std::errc()) throw std::runtime_error("invalid integer: " + std::string(text));
    return result;
}

static std::vector<Value> parse_values(const std::string& text) {
    std::vector<Value> result;
    Value value = 0;
    bool in_number = false;
    for (char c : text) {
        if (c >= '0' && c <= '9') {
            value = value * 10 + static_cast<Value>(c - '0');
            in_number = true;
        } else if (in_number) {
            result.push_back(value);
            value = 0;
            in_number = false;
        }
    }
    if (in_number) result.push_back(value);
    return result;
}

static Program parse_program(const std::string& text) {
    Program result;
    std::size_t cursor = 0;
    while (true) {
        const auto quote = text.find_first_of("\"'", cursor);
        if (quote == std::string::npos || quote + 2 >= text.size()) break;
        const char op = text[quote + 1];
        if (op != '+' && op != '-' && op != '*' && op != '/') {
            cursor = quote + 1;
            continue;
        }
        const auto close = text.find_first_of("]", quote + 2);
        if (close == std::string::npos) break;
        const auto numbers = parse_values(text.substr(quote + 2, close - quote - 2));
        if (numbers.size() >= 3) {
            result.push_back(Op{op, static_cast<int>(numbers[0]), static_cast<int>(numbers[1]), static_cast<int>(numbers[2])});
        }
        cursor = close + 1;
    }
    return result;
}

static std::vector<Puzzle> read_puzzles(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open puzzles file: " + path);
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("empty puzzles file");
    const auto header = csv_fields(line);
    std::unordered_map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < header.size(); ++i) index[trim(header[i])] = i;

    std::vector<Puzzle> result;
    while (std::getline(input, line)) {
        if (trim(line).empty()) continue;
        const auto row = csv_fields(line);
        auto get = [&](const char* name) -> const std::string& {
            const auto it = index.find(name);
            if (it == index.end() || it->second >= row.size()) throw std::runtime_error(std::string("missing column: ") + name);
            return row[it->second];
        };
        Puzzle puzzle;
        puzzle.id = get("id");
        puzzle.starts = parse_values(get("starting_values"));
        puzzle.targets = parse_values(get("targets"));
        puzzle.limit = parse_value(get("value_limit"));
        if (index.contains("registers")) puzzle.registers = static_cast<int>(parse_value(get("registers")));
        result.push_back(std::move(puzzle));
    }
    return result;
}

static std::unordered_map<std::string, Program> read_submission(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open submission file: " + path);
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("empty submission file");
    const auto header = csv_fields(line);
    std::unordered_map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < header.size(); ++i) index[trim(header[i])] = i;
    if (!index.contains("id") || !index.contains("program")) throw std::runtime_error("submission needs id and program columns");

    std::unordered_map<std::string, Program> result;
    while (std::getline(input, line)) {
        if (trim(line).empty()) continue;
        const auto row = csv_fields(line);
        if (index["id"] >= row.size() || index["program"] >= row.size()) continue;
        result[row[index["id"]]] = parse_program(row[index["program"]]);
    }
    return result;
}

static bool calculate(char op, Value a, Value b, Value limit, Value& out) {
    if (a == 0 || b == 0) return false;
    unsigned __int128 wide = 0;
    if (op == '+') {
        wide = static_cast<unsigned __int128>(a) + b;
    } else if (op == '-') {
        if (a <= b) return false;
        out = a - b;
        return out <= limit;
    } else if (op == '*') {
        if (a > limit / b) return false;
        out = a * b;
        return out > 0;
    } else if (op == '/') {
        if (a % b != 0) return false;
        out = a / b;
        return out > 0;
    } else {
        return false;
    }
    if (wide > limit) return false;
    out = static_cast<Value>(wide);
    return out > 0;
}

static bool verify(const Puzzle& puzzle, const Program& program) {
    std::vector<std::optional<Value>> registers(static_cast<std::size_t>(puzzle.registers));
    std::unordered_set<Value> seen(puzzle.starts.begin(), puzzle.starts.end());
    for (std::size_t i = 0; i < puzzle.starts.size() && i < registers.size(); ++i) registers[i] = puzzle.starts[i];
    for (const auto& instruction : program) {
        if (instruction.a < 0 || instruction.b < 0 || instruction.destination < 0 ||
            instruction.a >= puzzle.registers || instruction.b >= puzzle.registers || instruction.destination >= puzzle.registers) return false;
        if (!registers[instruction.a].has_value() || !registers[instruction.b].has_value()) return false;
        Value value = 0;
        if (!calculate(instruction.kind, *registers[instruction.a], *registers[instruction.b], puzzle.limit, value)) return false;
        registers[instruction.destination] = value;
        seen.insert(value);
    }
    for (Value target : puzzle.targets) if (!seen.contains(target)) return false;
    return true;
}

static Graph build_graph(const Puzzle& puzzle, const Program& program) {
    Graph graph;
    for (Value value : puzzle.starts) graph.recipes.emplace(value, Recipe{});
    std::vector<std::optional<Value>> registers(static_cast<std::size_t>(puzzle.registers));
    for (std::size_t i = 0; i < puzzle.starts.size() && i < registers.size(); ++i) registers[i] = puzzle.starts[i];
    for (const auto& instruction : program) {
        if (instruction.a < 0 || instruction.b < 0 || instruction.a >= puzzle.registers || instruction.b >= puzzle.registers ||
            !registers[instruction.a].has_value() || !registers[instruction.b].has_value()) break;
        Value value = 0;
        if (!calculate(instruction.kind, *registers[instruction.a], *registers[instruction.b], puzzle.limit, value)) break;
        const Value left = *registers[instruction.a];
        const Value right = *registers[instruction.b];
        graph.recipes.emplace(value, Recipe{instruction.kind, left, right});
        if (instruction.destination >= 0 && instruction.destination < puzzle.registers) registers[instruction.destination] = value;
    }
    return graph;
}

static bool depends_on(const Graph& graph, Value root, Value needle, std::unordered_set<Value>& visiting) {
    if (root == needle) return true;
    if (!visiting.insert(root).second) return false;
    const auto it = graph.recipes.find(root);
    if (it == graph.recipes.end() || it->second.op == 0) return false;
    return depends_on(graph, it->second.left, needle, visiting) || depends_on(graph, it->second.right, needle, visiting);
}

static std::vector<Value> reachable_values(const Puzzle& puzzle, const Graph& graph) {
    std::unordered_set<Value> starts(puzzle.starts.begin(), puzzle.starts.end());
    std::unordered_set<Value> seen;
    std::vector<Value> order;
    std::function<void(Value)> visit = [&](Value value) {
        if (!seen.insert(value).second || starts.contains(value)) return;
        const auto it = graph.recipes.find(value);
        if (it == graph.recipes.end() || it->second.op == 0) return;
        visit(it->second.left);
        visit(it->second.right);
        order.push_back(value);
    };
    for (Value target : puzzle.targets) visit(target);
    return order;
}

static std::optional<Program> schedule_graph(const Puzzle& puzzle, const Graph& graph, int trials, std::mt19937_64& rng) {
    const auto order = reachable_values(puzzle, graph);
    std::unordered_set<Value> starts(puzzle.starts.begin(), puzzle.starts.end());
    if (order.empty()) return verify(puzzle, {}) ? std::optional<Program>(Program{}) : std::nullopt;

    // Only final targets must remain live until the end.  Marking every
    // reachable node as required (the old code did that) prevents the
    // allocator from releasing perfectly safe intermediates and can make a
    // valid 48-register graph appear unschedulable.
    std::unordered_set<Value> needed(puzzle.targets.begin(), puzzle.targets.end());
    std::unordered_map<Value, int> uses;
    for (Value value : order) {
        const auto& recipe = graph.recipes.at(value);
        if (!starts.contains(recipe.left)) ++uses[recipe.left];
        if (!starts.contains(recipe.right)) ++uses[recipe.right];
    }

    std::optional<Program> best;
    for (int trial = 0; trial < std::max(1, trials); ++trial) {
        std::unordered_set<Value> done(starts.begin(), starts.end());
        std::unordered_map<Value, int> remaining = uses;
        std::vector<std::optional<Value>> registers(static_cast<std::size_t>(puzzle.registers));
        for (std::size_t i = 0; i < puzzle.starts.size() && i < registers.size(); ++i) registers[i] = puzzle.starts[i];
        Program program;
        const std::size_t start_count = starts.size();

        while (done.size() < start_count + order.size()) {
            std::vector<Value> ready;
            for (Value value : order) {
                if (done.contains(value)) continue;
                const auto& recipe = graph.recipes.at(value);
                if (done.contains(recipe.left) && done.contains(recipe.right)) ready.push_back(value);
            }
            if (ready.empty()) break;
            std::shuffle(ready.begin(), ready.end(), rng);
            std::stable_sort(ready.begin(), ready.end(), [&](Value a, Value b) {
                const auto& ra = graph.recipes.at(a);
                const auto& rb = graph.recipes.at(b);
                const int sa = remaining[a] * 100 + (needed.contains(a) ? 50 : 0);
                const int sb = remaining[b] * 100 + (needed.contains(b) ? 50 : 0);
                if (sa != sb) return sa > sb;
                return ra.op < rb.op;
            });
            const Value value = ready.front();
            const auto& recipe = graph.recipes.at(value);
            auto find_register = [&](Value needle) -> int {
                for (int i = 0; i < puzzle.registers; ++i) if (registers[static_cast<std::size_t>(i)] == needle) return i;
                return -1;
            };
            const int left_register = find_register(recipe.left);
            const int right_register = find_register(recipe.right);
            if (left_register < 0 || right_register < 0) break;

            int destination = -1;
            for (int i = 0; i < puzzle.registers; ++i) {
                if (!registers[static_cast<std::size_t>(i)].has_value()) { destination = i; break; }
            }
            if (destination < 0) {
                for (int i = 0; i < puzzle.registers; ++i) {
                    const auto old = registers[static_cast<std::size_t>(i)];
                    if (!old.has_value() || old == recipe.left || old == recipe.right) {
                        if (old.has_value() && remaining[*old] != 0) continue;
                        destination = i;
                        break;
                    }
                }
            }
            if (destination < 0) break;
            program.push_back(Op{recipe.op, left_register, right_register, destination});
            registers[static_cast<std::size_t>(destination)] = value;
            done.insert(value);
            if (!starts.contains(recipe.left)) --remaining[recipe.left];
            if (!starts.contains(recipe.right)) --remaining[recipe.right];
            for (Value source : {recipe.left, recipe.right}) {
                if (starts.contains(source) || remaining[source] != 0) continue;
                for (int i = 0; i < puzzle.registers; ++i) {
                    if (i != destination && registers[static_cast<std::size_t>(i)] == source) {
                        registers[static_cast<std::size_t>(i)].reset();
                    }
                }
            }
        }

        if (done.size() != start_count + order.size() || !verify(puzzle, program)) continue;
        if (!best.has_value() || program.size() < best->size()) best = std::move(program);
    }
    return best;
}

static std::vector<Value> unique_values(const Graph& graph) {
    std::vector<Value> values;
    values.reserve(graph.recipes.size());
    for (const auto& [value, _] : graph.recipes) values.push_back(value);
    return values;
}

static std::size_t recipe_cost(const Graph& graph, Value value, std::unordered_map<Value, std::size_t>& memo,
                               std::unordered_set<Value>& visiting, std::size_t depth = 0) {
    if (depth > 512) return 1000000;
    const auto memo_it = memo.find(value);
    if (memo_it != memo.end()) return memo_it->second;
    const auto recipe_it = graph.recipes.find(value);
    if (recipe_it == graph.recipes.end() || recipe_it->second.op == 0) return 0;
    if (!visiting.insert(value).second) return 1000000;
    const auto& recipe = recipe_it->second;
    const std::size_t cost = 1 + recipe_cost(graph, recipe.left, memo, visiting, depth + 1) +
                             recipe_cost(graph, recipe.right, memo, visiting, depth + 1);
    visiting.erase(value);
    memo.emplace(value, cost);
    return cost;
}

static std::vector<AffineCandidate> make_candidates(const Puzzle& puzzle, const Graph& graph, std::size_t capacity, bool use_cuda) {
    std::unordered_set<Value> starts(puzzle.starts.begin(), puzzle.starts.end());
    std::unordered_set<Value> targets(puzzle.targets.begin(), puzzle.targets.end());
    std::vector<Value> all = unique_values(graph);
    std::vector<Value> hubs;
    std::vector<Value> q_values;
    std::vector<Value> large_q_values;
    std::vector<Value> residue_values;
    std::unordered_set<Value> residue_seen;
    std::unordered_map<Value, int> fanout;
    for (const auto& [_, recipe] : graph.recipes) {
        if (recipe.op == 0) continue;
        ++fanout[recipe.left];
        ++fanout[recipe.right];
    }
    for (Value value : all) {
        if (value > 1 && !targets.contains(value) && !starts.contains(value)) hubs.push_back(value);
        if (value > 1 && value <= 2048) q_values.push_back(value);
        if (value > 2048) large_q_values.push_back(value);
        if (value > 0 && !targets.contains(value) && residue_seen.insert(value).second) residue_values.push_back(value);
    }
    for (Value value : puzzle.starts) {
        if (value > 1 && value <= 2048) q_values.push_back(value);
        if (value > 2048) large_q_values.push_back(value);
        if (residue_seen.insert(value).second) residue_values.push_back(value);
    }
    // Targets are valid affine anchors too.  The old search deliberately
    // excluded them, which missed the common construction
    //   target_b = target_a * q +/- residue
    // and its quotient inverse.  A replacement may use another target as an
    // already-required value, so it is safe as long as the dependency check
    // below rejects cycles.
    for (Value value : puzzle.targets) {
        if (graph.recipes.contains(value) && value > 1 && !starts.contains(value)) hubs.push_back(value);
    }
    std::sort(hubs.begin(), hubs.end());
    hubs.erase(std::unique(hubs.begin(), hubs.end()), hubs.end());
    std::sort(hubs.begin(), hubs.end(), [&](Value a, Value b) {
        if (fanout[a] != fanout[b]) return fanout[a] > fanout[b];
        return a < b;
    });
    std::sort(q_values.begin(), q_values.end());
    std::sort(large_q_values.begin(), large_q_values.end(), [&](Value a, Value b) {
        if (fanout[a] != fanout[b]) return fanout[a] > fanout[b];
        return a < b;
    });
    std::sort(residue_values.begin(), residue_values.end());
    q_values.erase(std::unique(q_values.begin(), q_values.end()), q_values.end());
    large_q_values.erase(std::unique(large_q_values.begin(), large_q_values.end()), large_q_values.end());
    // Wide rows dominate total work.  They already skip the expensive cone
    // rebuild below, so keep their affine pool deliberately small as well;
    // otherwise one row can spend minutes in the CPU fallback before the
    // fair scheduler reaches the remaining puzzles.
    const bool wide_puzzle = puzzle.targets.size() >= 30;
    const std::size_t hub_limit = wide_puzzle ? 32 : 256;
    const std::size_t q_limit = wide_puzzle ? 16 : 96;
    const std::size_t residue_limit = wide_puzzle ? 256 : 2048;
    if (hubs.size() > hub_limit) hubs.resize(hub_limit);
    const std::size_t large_q_limit = wide_puzzle ? 4 : 16;
    const std::size_t small_q_limit = q_limit > large_q_limit ? q_limit - large_q_limit : 0;
    if (q_values.size() > small_q_limit) q_values.resize(small_q_limit);
    for (Value value : large_q_values) {
        if (q_values.size() >= q_limit) break;
        if (std::find(q_values.begin(), q_values.end(), value) == q_values.end()) q_values.push_back(value);
    }
    std::sort(q_values.begin(), q_values.end());
    if (residue_values.size() > residue_limit) residue_values.resize(residue_limit);
    std::vector<Value> target_values = puzzle.targets;
    // Count values that belong exclusively to one target cone.  Replacing a
    // target whose old nodes are shared cannot reduce the graph, even when a
    // recursive recipe-cost estimate looks large; use this private count to
    // rank the deeper bridge family below.
    std::unordered_map<Value, std::size_t> target_use;
    std::function<void(Value, std::unordered_set<Value>&)> collect_target_cone =
        [&](Value value, std::unordered_set<Value>& out) {
            if (starts.contains(value) || !out.insert(value).second) return;
            ++target_use[value];
            const auto it = graph.recipes.find(value);
            if (it == graph.recipes.end() || it->second.op == 0) return;
            collect_target_cone(it->second.left, out);
            collect_target_cone(it->second.right, out);
        };
    for (Value target : target_values) {
        std::unordered_set<Value> cone;
        collect_target_cone(target, cone);
    }
    std::unordered_map<Value, std::size_t> target_private_cost;
    for (Value target : target_values) {
        std::unordered_set<Value> cone;
        std::function<void(Value)> collect_private = [&](Value value) {
            if (starts.contains(value) || !cone.insert(value).second) return;
            const auto use = target_use.find(value);
            if (use != target_use.end() && use->second == 1) ++target_private_cost[target];
            const auto it = graph.recipes.find(value);
            if (it == graph.recipes.end() || it->second.op == 0) return;
            collect_private(it->second.left);
            collect_private(it->second.right);
        };
        collect_private(target);
    }
    const auto safe_shared_operand = [&](Value, Value value) {
        if (starts.contains(value)) return true;
        if (targets.contains(value)) return true;
        const auto it = target_use.find(value);
        return it == target_use.end() || it->second > 1;
    };
    std::vector<RawMathCandidate> raw;
    const std::size_t raw_capacity = std::min<std::size_t>(capacity, wide_puzzle ? 256 : 4096);
    bool gpu_ok = false;
    if (use_cuda) {
        try { gpu_ok = gpu_generate_math_candidates(target_values, hubs, q_values, residue_values, puzzle.limit, raw, raw_capacity); }
        catch (const std::exception&) { gpu_ok = false; }
    }
    if (!gpu_ok) {
        for (std::size_t ti = 0; ti < target_values.size(); ++ti) {
            for (std::size_t hi = 0; hi < hubs.size(); ++hi) {
                for (std::size_t qi = 0; qi < q_values.size(); ++qi) {
                    const Value hub = hubs[hi];
                    const Value q = q_values[qi];
                    const Value target = target_values[ti];
                    if (hub <= puzzle.limit / q) {
                        const Value product = hub * q;
                        if (target != product) {
                            const Value residue = target > product ? target - product : product - target;
                            if (std::binary_search(residue_values.begin(), residue_values.end(), residue)) raw.push_back(RawMathCandidate{
                                static_cast<std::uint32_t>(ti), static_cast<std::uint32_t>(hi), static_cast<std::uint32_t>(qi), residue,
                                static_cast<std::int8_t>(target > product ? 1 : -1), 1});
                        }
                    }
                    if (target <= puzzle.limit / q) {
                        const Value intermediate = target * q;
                        if (intermediate != hub) {
                            const Value quotient_residue = intermediate > hub ? intermediate - hub : hub - intermediate;
                            if (std::binary_search(residue_values.begin(), residue_values.end(), quotient_residue)) {
                                raw.push_back(RawMathCandidate{
                                    static_cast<std::uint32_t>(ti), static_cast<std::uint32_t>(hi), static_cast<std::uint32_t>(qi),
                                    quotient_residue, static_cast<std::int8_t>(intermediate > hub ? 1 : -1), 2});
                            }
                        }
                    }
                    if (raw.size() >= raw_capacity) break;
                }
                if (raw.size() >= raw_capacity) break;
            }
            if (raw.size() >= raw_capacity) break;
        }
    }

    std::vector<AffineCandidate> result;
    result.reserve(raw.size());
    // Compute the old cost once per target.  Reusing this memo keeps ranking
    // cheap while distinguishing a one-step replacement for a short target
    // from the same replacement for a genuinely expensive private cone.
    std::unordered_map<Value, std::size_t> target_costs;
    std::unordered_map<Value, std::size_t> target_cost_memo;
    for (Value target : target_values) {
        std::unordered_set<Value> visiting;
        target_costs[target] = recipe_cost(graph, target, target_cost_memo, visiting);
    }
    const auto target_cost_hint = [&](Value target) -> std::size_t {
        const auto it = target_costs.find(target);
        return it == target_costs.end() ? 0 : it->second;
    };

    // A second mathematical family uses an existing target as an affine anchor.
    // If a target difference is already in the value graph, one target can be
    // rebuilt from the other in a single instruction. This is the simplest
    // non-local replacement and often removes an entire private cone.
    for (std::size_t i = 0; i < target_values.size(); ++i) {
        for (std::size_t j = i + 1; j < target_values.size(); ++j) {
            const Value a = target_values[i];
            const Value b = target_values[j];
            const Value high = std::max(a, b);
            const Value low = std::min(a, b);
            const Value difference = high - low;
            if (difference == 0 || !graph.recipes.contains(difference)) continue;
            std::unordered_set<Value> first_visit;
            std::unordered_set<Value> second_visit;
            if (!depends_on(graph, low, high, first_visit)) {
                result.push_back(AffineCandidate{'d', high, low, 1, difference, low, 1, 12.0});
            }
            if (!depends_on(graph, high, low, second_visit)) {
                result.push_back(AffineCandidate{'d', low, high, 1, difference, high, -1, -2.0});
            }

            // The dual relation is just as useful: if the graph already
            // contains a+b, either target can be rebuilt with one subtraction
            // from that shared sum.  The affine generator only considers
            // hub*q +/- residue, so it otherwise misses this exact one-step
            // replacement when the multiplier is not a small graph value.
            if (a <= puzzle.limit - b) {
                const Value sum = a + b;
                if (graph.recipes.contains(sum)) {
                    std::unordered_set<Value> first_sum_visit;
                    std::unordered_set<Value> second_sum_visit;
                    if (!depends_on(graph, sum, b, first_sum_visit) &&
                        !depends_on(graph, a, b, second_sum_visit)) {
                        result.push_back(AffineCandidate{'s', b, sum, 1, a, sum, -1, 13.0});
                    }
                    first_sum_visit.clear();
                    second_sum_visit.clear();
                    if (!depends_on(graph, sum, a, first_sum_visit) &&
                        !depends_on(graph, b, a, second_sum_visit)) {
                        result.push_back(AffineCandidate{'s', a, sum, 1, b, sum, -1, 13.0});
                    }
                }
            }
        }
    }
    // A target pair can also be related by an existing exact quotient.  This
    // is a one-instruction replacement, whereas the affine kernel only sees a
    // quotient after adding a non-zero residue.  Keep the two directions when
    // they are legal; the dependency check in apply_candidate handles the
    // rare cyclic graph.
    for (std::size_t i = 0; i < target_values.size(); ++i) {
        for (std::size_t j = 0; j < target_values.size(); ++j) {
            if (i == j) continue;
            const Value anchor = target_values[i];
            const Value target = target_values[j];
            if (anchor > 1 && target % anchor == 0) {
                const Value q = target / anchor;
                if (q > 1 && graph.recipes.contains(q)) {
                    std::unordered_set<Value> visiting;
                    if (!depends_on(graph, anchor, target, visiting) &&
                        !depends_on(graph, q, target, visiting)) {
                        const std::size_t old_cost = target_cost_hint(target);
                        result.push_back(AffineCandidate{'t', target, anchor, q, 0, target, 1,
                                                         static_cast<double>(old_cost) - 1.0});
                    }
                }
            }
            if (target > 0 && anchor % target == 0) {
                const Value q = anchor / target;
                if (q > 1 && graph.recipes.contains(q)) {
                    std::unordered_set<Value> visiting;
                    if (!depends_on(graph, anchor, target, visiting) &&
                        !depends_on(graph, q, target, visiting)) {
                        const std::size_t old_cost = target_cost_hint(target);
                        result.push_back(AffineCandidate{'v', target, anchor, q, 0, anchor, 1,
                                                         static_cast<double>(old_cost) - 1.0});
                    }
                }
            }
        }
    }

    // Extend exact product/quotient rewrites from target pairs to the whole
    // existing value graph.  A private target cone often already contains a
    // product or a quotient that can be shared with another target; restricting
    // this relation to target pairs leaves that one-instruction replacement
    // invisible.
    std::vector<Value> exact_pool = all;
    exact_pool.insert(exact_pool.end(), puzzle.starts.begin(), puzzle.starts.end());
    std::sort(exact_pool.begin(), exact_pool.end());
    exact_pool.erase(std::unique(exact_pool.begin(), exact_pool.end()), exact_pool.end());
    if (exact_pool.size() > 512) exact_pool.resize(512);
    std::unordered_set<Value> available(exact_pool.begin(), exact_pool.end());

    // Read every incumbent recipe for distributive rewrites.  The bounded
    // coefficient generator below only sees a small q pool, and restricting
    // this scan to final targets misses shared internal nodes with the same
    // large-factor pattern:
    //
    //     a*b +/- a*c  ->  a*(b +/- c).
    //
    // When b +/- c is new, the replacement has two new nodes instead of the
    // old three-node product/product/sum tail; when it is present, only the
    // final multiplication is needed.
    std::vector<Value> factor_values = all;
    std::sort(factor_values.begin(), factor_values.end());
    factor_values.erase(std::unique(factor_values.begin(), factor_values.end()), factor_values.end());
    for (Value target : factor_values) {
        const auto target_it = graph.recipes.find(target);
        if (target_it == graph.recipes.end() ||
            (target_it->second.op != '+' && target_it->second.op != '-')) continue;
        const auto left_it = graph.recipes.find(target_it->second.left);
        const auto right_it = graph.recipes.find(target_it->second.right);
        if (left_it == graph.recipes.end() || right_it == graph.recipes.end() ||
            left_it->second.op != '*' || right_it->second.op != '*') continue;
        const std::array<std::pair<Value, Value>, 2> left_parts{{
            {left_it->second.left, left_it->second.right},
            {left_it->second.right, left_it->second.left}}};
        const std::array<std::pair<Value, Value>, 2> right_parts{{
            {right_it->second.left, right_it->second.right},
            {right_it->second.right, right_it->second.left}}};
        bool emitted = false;
        for (const auto& [common, first_factor] : left_parts) {
            for (const auto& [other_common, second_factor] : right_parts) {
                if (emitted || common != other_common || common <= 1 ||
                    first_factor <= 1 || second_factor <= 1) continue;
                Value coefficient = 0;
                if (target_it->second.op == '+') {
                    if (first_factor > puzzle.limit - second_factor) continue;
                    coefficient = first_factor + second_factor;
                } else {
                    if (first_factor <= second_factor) continue;
                    coefficient = first_factor - second_factor;
                }
                if (coefficient <= 1 || common > puzzle.limit / coefficient ||
                    common * coefficient != target) continue;
                const Value left_product = target_it->second.left;
                const Value right_product = target_it->second.right;
                // If either product feeds another graph recipe, replacing this
                // target cannot remove that product.  A one-target rewrite
                // would then add a coefficient node without reducing the
                // reachable graph, so defer it until a bundle rewrite exists.
                if (fanout[left_product] > 1 || fanout[right_product] > 1) continue;
                std::unordered_set<Value> visiting;
                if (depends_on(graph, common, target, visiting) ||
                    depends_on(graph, first_factor, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, second_factor, target, visiting)) continue;
                std::unordered_set<Value> factor_cost_visiting;
                const std::size_t old_cost = recipe_cost(graph, target, target_cost_memo, factor_cost_visiting);
                if (available.contains(coefficient)) {
                    visiting.clear();
                    if (depends_on(graph, coefficient, target, visiting)) continue;
                    result.push_back(AffineCandidate{'t', target, common, coefficient, 0, target, 1,
                                                     static_cast<double>(old_cost) + 100.0});
                } else {
                    const Value low_factor = target_it->second.op == '+' ? first_factor : std::min(first_factor, second_factor);
                    const Value high_factor = target_it->second.op == '+' ? second_factor : std::max(first_factor, second_factor);
                    result.push_back(AffineCandidate{'f', target, common, low_factor, high_factor,
                                                     coefficient, target_it->second.op == '+' ? 1 : -1,
                                                     static_cast<double>(old_cost) + 100.0,
                                                     0, high_factor, 0});
                }
                emitted = true;
            }
        }
    }

    // A target pair can share a difference even when that difference is not
    // present in the incumbent graph yet.  Build a small one-step lookup over
    // the existing values and expose
    //
    //   high = low + (x op y)
    //   low  = high - (x op y)
    //
    // as a single basin candidate.  The extra node is paid once, while the
    // target's old private cone can disappear after scheduling.  This is the
    // first cross-target construction that deliberately creates a new shared
    // bridge instead of requiring the bridge to have already been produced.
    std::unordered_map<Value, Recipe> one_step_bridges;
    const std::size_t bridge_pool_limit = wide_puzzle ? 96 : 160;
    std::vector<Value> bridge_pool = exact_pool;
    if (bridge_pool.size() > bridge_pool_limit) bridge_pool.resize(bridge_pool_limit);
    one_step_bridges.reserve(bridge_pool.size() * bridge_pool.size());
    // Addition and multiplication are commutative, but subtraction and exact
    // division are directional.  The old i<=j loop therefore generated no
    // useful quotient bridge and discarded every x-y bridge with x>y because
    // the pool is sorted.  Keep the cheap half for the commutative operations
    // and enumerate both directions for the other two operations.
    for (std::size_t i = 0; i < bridge_pool.size(); ++i) {
        for (std::size_t j = i; j < bridge_pool.size(); ++j) {
            const Value left = bridge_pool[i];
            const Value right = bridge_pool[j];
            for (char op : {'+', '*'}) {
                Value value = 0;
                if (!calculate(op, left, right, puzzle.limit, value) || available.contains(value) ||
                    one_step_bridges.contains(value)) {
                    continue;
                }
                one_step_bridges.emplace(value, Recipe{op, left, right});
            }
        }
    }
    for (Value left : bridge_pool) {
        for (Value right : bridge_pool) {
            for (char op : {'-', '/'}) {
                Value value = 0;
                if (!calculate(op, left, right, puzzle.limit, value) || available.contains(value) ||
                    one_step_bridges.contains(value)) {
                    continue;
                }
                one_step_bridges.emplace(value, Recipe{op, left, right});
            }
        }
    }

    // Two-bridge identities: both operands of the final target operation may
    // be one step away from the incumbent graph.  Derive the second bridge
    // from each first bridge instead of doing a quadratic bridge-pair scan.
    const std::size_t two_bridge_limit = wide_puzzle ? 24 : 96;
    std::vector<Value> bridge_values;
    bridge_values.reserve(one_step_bridges.size());
    for (const auto& [value, _] : one_step_bridges) bridge_values.push_back(value);
    std::sort(bridge_values.begin(), bridge_values.end());
    for (Value target : target_values) {
        std::size_t added = 0;
        std::unordered_set<std::uint64_t> pair_seen;
        auto emit_two_bridge = [&](Value first, Value second, char target_op) {
            if (added >= two_bridge_limit || first == 0 || second == 0 ||
                first == second || first == target || second == target) return;
            const auto first_it = one_step_bridges.find(first);
            const auto second_it = one_step_bridges.find(second);
            if (first_it == one_step_bridges.end() || second_it == one_step_bridges.end()) return;
            Value value = 0;
            if (!calculate(target_op, first, second, puzzle.limit, value) || value != target) return;
            const std::uint64_t key = static_cast<std::uint64_t>(first ^ (second * 0x9E3779B97F4A7C15ULL) ^
                                                                  (static_cast<std::uint64_t>(target_op) << 56));
            if (!pair_seen.insert(key).second) return;
            std::unordered_set<Value> visiting;
            if (depends_on(graph, first_it->second.left, target, visiting) ||
                depends_on(graph, first_it->second.right, target, visiting)) return;
            visiting.clear();
            if (depends_on(graph, second_it->second.left, target, visiting) ||
                depends_on(graph, second_it->second.right, target, visiting)) return;
            if (!safe_shared_operand(target, first_it->second.left) ||
                !safe_shared_operand(target, first_it->second.right) ||
                !safe_shared_operand(target, second_it->second.left) ||
                !safe_shared_operand(target, second_it->second.right)) return;
            AffineCandidate candidate{'G', target, first, 0, second, target, 1,
                                      static_cast<double>(target_cost_hint(target)) - 3.0,
                                      first_it->second.left, first_it->second.right, first};
            candidate.residue_op = first_it->second.op;
            candidate.hub3 = second_it->second.left;
            candidate.q3 = second_it->second.right;
            candidate.residue_op2 = second_it->second.op;
            candidate.target_op = target_op;
            result.push_back(candidate);
            ++added;
        };
        for (Value first : bridge_values) {
            if (added >= two_bridge_limit) break;
            if (first < target) emit_two_bridge(first, target - first, '+');
            if (first > target) emit_two_bridge(first, first - target, '-');
            if (target <= puzzle.limit - first) emit_two_bridge(target + first, first, '-');
            if (target > 1 && first % target == 0) emit_two_bridge(first, first / target, '/');
            if (target > 1 && first <= puzzle.limit / target) emit_two_bridge(first * target, first, '/');
            if (target % first == 0) emit_two_bridge(first, target / first, '*');
        }
    }

    // Two-step residue bridges: a large private target cone often ends in
    //   target = product +/- (x op y) op2 z
    // where x op y is absent from the incumbent graph.  The previous bridge
    // family stopped after one fresh residue instruction, so it could not see
    // this common three-node tail.  Search the required residue backwards
    // through one-step bridges and existing values; this avoids materialising
    // the full two-step value universe.
    std::vector<Value> two_step_pool = exact_pool;
    const std::size_t two_step_cache_limit = wide_puzzle ? 4 : 8;
    std::unordered_map<Value, std::vector<std::pair<Recipe, Recipe>>> two_step_cache;
    auto two_step_witnesses = [&](Value goal) -> const std::vector<std::pair<Recipe, Recipe>>& {
        const auto cached = two_step_cache.find(goal);
        if (cached != two_step_cache.end()) return cached->second;
        auto& witnesses = two_step_cache[goal];
        if (goal == 0 || graph.recipes.contains(goal) || starts.contains(goal)) return witnesses;
        const auto add = [&](Value first, char second_op, Value left, Value right) {
            if (witnesses.size() >= two_step_cache_limit) return;
            const auto first_it = one_step_bridges.find(first);
            if (first_it == one_step_bridges.end() || graph.recipes.contains(first) || starts.contains(first)) return;
            Value value = 0;
            if (!calculate(second_op, left, right, puzzle.limit, value) || value != goal) return;
            for (const auto& [old_first, old_second] : witnesses) {
                if (old_first.op == first_it->second.op && old_first.left == first_it->second.left &&
                    old_first.right == first_it->second.right && old_second.op == second_op &&
                    old_second.left == left && old_second.right == right) return;
            }
            witnesses.emplace_back(first_it->second, Recipe{second_op, left, right});
        };
        for (Value base : two_step_pool) {
            if (witnesses.size() >= two_step_cache_limit) break;
            if (base == 0) continue;
            if (goal > base) add(goal - base, '+', goal - base, base);
            if (goal <= puzzle.limit - base) add(goal + base, '-', goal + base, base);
            if (base > goal) add(base - goal, '-', base, base - goal);
            if (goal % base == 0) add(goal / base, '*', goal / base, base);
            if (goal <= puzzle.limit / base) add(goal * base, '/', goal * base, base);
            if (base % goal == 0) add(base / goal, '/', base, base / goal);
        }
        return witnesses;
    };
    for (Value target : target_values) {
        std::size_t added = 0;
        const std::size_t limit = wide_puzzle ? 24 : 96;
        std::unordered_set<std::uint64_t> seen;
        auto emit_two_step = [&](Value product, Value hub, Value q, int sign) {
            if (added >= limit || product == 0 || product == target) return;
            const Value residue = target > product ? target - product : product - target;
            if (residue == 0 || graph.recipes.contains(residue) || starts.contains(residue)) return;
            std::unordered_set<Value> visiting;
            if (depends_on(graph, hub, target, visiting) ||
                (q != 1 && depends_on(graph, q, target, visiting))) return;
            if (!safe_shared_operand(target, product) ||
                !safe_shared_operand(target, hub) ||
                (q != 1 && !safe_shared_operand(target, q))) return;
            const auto& witnesses = two_step_witnesses(residue);
            for (const auto& [first_recipe, second_recipe] : witnesses) {
                visiting.clear();
                if (depends_on(graph, first_recipe.left, target, visiting) ||
                    depends_on(graph, first_recipe.right, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, second_recipe.left, target, visiting) ||
                    depends_on(graph, second_recipe.right, target, visiting)) continue;
                if (!safe_shared_operand(target, first_recipe.left) ||
                    !safe_shared_operand(target, first_recipe.right) ||
                    !safe_shared_operand(target, second_recipe.left) ||
                    !safe_shared_operand(target, second_recipe.right)) continue;
                const std::uint64_t key = static_cast<std::uint64_t>(product ^ (residue * 0x9E3779B97F4A7C15ULL) ^
                                                                      (static_cast<std::uint64_t>(sign > 0) << 63));
                if (!seen.insert(key).second) continue;
                const std::size_t new_cost = (graph.recipes.contains(product) || starts.contains(product)) ? 3 : 4;
                const std::size_t old_cost = target_private_cost[target];
                if (old_cost <= new_cost) continue;
                result.push_back(AffineCandidate{'J', target, hub, q, residue, product, sign,
                                                 static_cast<double>(old_cost) - static_cast<double>(new_cost) + 1000.0,
                                                 first_recipe.left, first_recipe.right, product,
                                                 first_recipe.op, second_recipe.left, second_recipe.right,
                                                 second_recipe.op, 0});
                ++added;
                break;
            }
        };
        for (Value product : exact_pool) {
            if (added >= limit) break;
            if (product == target) continue;
            emit_two_step(product, product, 1, target >= product ? 1 : -1);
        }
        if (added >= limit) continue;
        for (Value hub : hubs) {
            if (added >= limit) break;
            for (Value q : q_values) {
                if (q <= 1 || hub > puzzle.limit / q) continue;
                const Value product = hub * q;
                if (graph.recipes.contains(product) || product == target) continue;
                emit_two_step(product, hub, q, target >= product ? 1 : -1);
                if (added >= limit) break;
            }
        }
    }

    // Cross-target two-step differences.  A target already required by the
    // puzzle is a free anchor: if high = low + residue and residue needs two
    // fresh instructions, the three-node replacement can still remove a
    // longer private cone of high.  This is the pair version of J and does
    // not require the difference to have existed in the incumbent graph.
    for (std::size_t i = 0; i < target_values.size(); ++i) {
        for (std::size_t j = i + 1; j < target_values.size(); ++j) {
            const Value a = target_values[i];
            const Value b = target_values[j];
            const Value high = std::max(a, b);
            const Value low = std::min(a, b);
            const Value difference = high - low;
            if (difference == 0) continue;
            const auto& witnesses = two_step_witnesses(difference);
            for (const auto& [first_recipe, second_recipe] : witnesses) {
                if (!safe_shared_operand(high, first_recipe.left) ||
                    !safe_shared_operand(high, first_recipe.right) ||
                    !safe_shared_operand(high, second_recipe.left) ||
                    !safe_shared_operand(high, second_recipe.right)) continue;
                std::unordered_set<Value> visiting;
                if (depends_on(graph, low, high, visiting) ||
                    depends_on(graph, first_recipe.left, high, visiting) ||
                    depends_on(graph, first_recipe.right, high, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, second_recipe.left, high, visiting) ||
                    depends_on(graph, second_recipe.right, high, visiting)) continue;
                if (target_private_cost[high] <= 3) continue;
                result.push_back(AffineCandidate{'J', high, low, 1, difference, low, 1,
                                                 static_cast<double>(target_private_cost[high]) - 3.0 + 1000.0,
                                                 first_recipe.left, first_recipe.right, low,
                                                 first_recipe.op, second_recipe.left, second_recipe.right,
                                                 second_recipe.op, 0});
                break;
            }
            for (const auto& [first_recipe, second_recipe] : witnesses) {
                if (!safe_shared_operand(low, first_recipe.left) ||
                    !safe_shared_operand(low, first_recipe.right) ||
                    !safe_shared_operand(low, second_recipe.left) ||
                    !safe_shared_operand(low, second_recipe.right)) continue;
                std::unordered_set<Value> visiting;
                if (depends_on(graph, high, low, visiting) ||
                    depends_on(graph, first_recipe.left, low, visiting) ||
                    depends_on(graph, first_recipe.right, low, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, second_recipe.left, low, visiting) ||
                    depends_on(graph, second_recipe.right, low, visiting)) continue;
                if (target_private_cost[low] <= 3) continue;
                result.push_back(AffineCandidate{'J', low, high, 1, difference, high, -1,
                                                 static_cast<double>(target_private_cost[low]) - 3.0 + 1000.0,
                                                 first_recipe.left, first_recipe.right, high,
                                                 first_recipe.op, second_recipe.left, second_recipe.right,
                                                 second_recipe.op, 0});
                break;
            }
        }
    }
    for (std::size_t i = 0; i < target_values.size(); ++i) {
        for (std::size_t j = i + 1; j < target_values.size(); ++j) {
            const Value a = target_values[i];
            const Value b = target_values[j];
            const Value high = std::max(a, b);
            const Value low = std::min(a, b);
            const Value difference = high - low;
            const auto bridge = one_step_bridges.find(difference);
            if (difference == 0 || bridge == one_step_bridges.end()) continue;
            std::unordered_set<Value> visiting;
            if (!depends_on(graph, low, high, visiting)) {
                visiting.clear();
                if (!depends_on(graph, bridge->second.left, high, visiting)) {
                    visiting.clear();
                    if (!depends_on(graph, bridge->second.right, high, visiting)) {
                        AffineCandidate candidate{'D', high, low, 1, difference, difference, 1, 0.0,
                                                  bridge->second.left, bridge->second.right, difference};
                        candidate.residue_op = bridge->second.op;
                        candidate.score = static_cast<double>(target_cost_hint(high)) - 2.0;
                        result.push_back(candidate);
                    }
                }
            }
            visiting.clear();
            if (!depends_on(graph, high, low, visiting)) {
                visiting.clear();
                if (!depends_on(graph, bridge->second.left, low, visiting)) {
                    visiting.clear();
                    if (!depends_on(graph, bridge->second.right, low, visiting)) {
                        AffineCandidate candidate{'D', low, high, 1, difference, difference, -1, 0.0,
                                                  bridge->second.left, bridge->second.right, difference};
                        candidate.residue_op = bridge->second.op;
                        candidate.score = static_cast<double>(target_cost_hint(low)) - 2.0;
                        result.push_back(candidate);
                    }
                }
            }
        }
    }

    // The same bridge idea applies to exact target quotients.  If t = a*q or
    // a = t*q and q is one step away from the existing pool, construct q once
    // and use the target relation directly.  Requiring q to be present in the
    // incumbent graph would miss this cheaper shared factorization.
    for (std::size_t i = 0; i < target_values.size(); ++i) {
        for (std::size_t j = 0; j < target_values.size(); ++j) {
            if (i == j) continue;
            const Value anchor = target_values[i];
            const Value target = target_values[j];
            if (anchor > 1 && target % anchor == 0) {
                const Value quotient = target / anchor;
                const auto bridge = one_step_bridges.find(quotient);
                if (quotient > 1 && !available.contains(quotient) && bridge != one_step_bridges.end()) {
                    std::unordered_set<Value> visiting;
                    if (!depends_on(graph, anchor, target, visiting)) {
                        visiting.clear();
                        if (!depends_on(graph, bridge->second.left, target, visiting)) {
                            visiting.clear();
                            if (!depends_on(graph, bridge->second.right, target, visiting)) {
                                AffineCandidate candidate{'T', target, anchor, quotient, 0, target, 1, 0.0,
                                                          bridge->second.left, bridge->second.right, quotient};
                                candidate.residue_op = bridge->second.op;
                                candidate.score = static_cast<double>(target_cost_hint(target)) - 2.0;
                                result.push_back(candidate);
                            }
                        }
                    }
                }
            }
            if (target > 1 && anchor % target == 0) {
                const Value quotient = anchor / target;
                const auto bridge = one_step_bridges.find(quotient);
                if (quotient > 1 && !available.contains(quotient) && bridge != one_step_bridges.end()) {
                    std::unordered_set<Value> visiting;
                    if (!depends_on(graph, anchor, target, visiting)) {
                        visiting.clear();
                        if (!depends_on(graph, bridge->second.left, target, visiting)) {
                            visiting.clear();
                            if (!depends_on(graph, bridge->second.right, target, visiting)) {
                                AffineCandidate candidate{'V', target, anchor, quotient, 0, anchor, 1, 0.0,
                                                          bridge->second.left, bridge->second.right, quotient};
                                candidate.residue_op = bridge->second.op;
                                candidate.score = static_cast<double>(target_cost_hint(target)) - 2.0;
                                result.push_back(candidate);
                            }
                        }
                    }
                }
            }
        }
    }

    // Cross-target affine relations deserve a separate pass from the capped
    // wide-row kernel.  A target can be the hub for another target even when
    // its multiplier is large or ranked below the 16 ordinary q values:
    //
    //     target_b = target_a * q +/- residue.
    //
    // The relation is still a two-node replacement when q and residue already
    // exist.  Limit the high-fanout q pool and the number of proposals per
    // target so this pass does not recreate the full Cartesian product.
    std::vector<Value> pair_q_values = exact_pool;
    std::sort(pair_q_values.begin(), pair_q_values.end(), [&](Value a, Value b) {
        if (fanout[a] != fanout[b]) return fanout[a] > fanout[b];
        return a < b;
    });
    pair_q_values.erase(std::unique(pair_q_values.begin(), pair_q_values.end()), pair_q_values.end());
    const std::size_t pair_q_limit = wide_puzzle ? 96 : 256;
    if (pair_q_values.size() > pair_q_limit) pair_q_values.resize(pair_q_limit);
    const std::size_t pair_affine_limit = wide_puzzle ? 48 : 128;
    for (Value target : target_values) {
        std::size_t added = 0;
        for (Value hub : target_values) {
            if (added >= pair_affine_limit || hub == target || hub <= 0) continue;
            for (Value q : pair_q_values) {
                if (added >= pair_affine_limit || q <= 1 || hub > puzzle.limit / q) continue;
                const Value product = hub * q;
                if (product == target) continue;
                const Value residue = target > product ? target - product : product - target;
                if (residue == 0 || !available.contains(residue)) continue;
                if (product < residue && target < product) continue;
                std::unordered_set<Value> visiting;
                if (depends_on(graph, hub, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, q, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, residue, target, visiting)) continue;
                const std::size_t old_cost = target_cost_hint(target);
                const std::size_t new_cost = graph.recipes.contains(product) ? 1 : 2;
                result.push_back(AffineCandidate{'m', target, hub, q, residue, product,
                                                 target > product ? 1 : -1,
                                                 static_cast<double>(old_cost) - static_cast<double>(new_cost)});
                ++added;
            }
        }
    }

    // Generalized affine bridges: the residue itself may be one new
    // arithmetic step away from the existing graph.  This covers
    //
    //     target = hub * q +/- (a op b)
    //
    // in three new nodes (bridge, product, target), a construction that is
    // not expressible by the ordinary affine family when the residue is not
    // already stored.  Keep a per-target cap because the bridge table is
    // intentionally broader than the final proposal list.
    std::vector<Value> bridge_hubs = puzzle.starts;
    bridge_hubs.insert(bridge_hubs.end(), hubs.begin(), hubs.end());
    std::sort(bridge_hubs.begin(), bridge_hubs.end(), [&](Value a, Value b) {
        if (fanout[a] != fanout[b]) return fanout[a] > fanout[b];
        return a < b;
    });
    bridge_hubs.erase(std::unique(bridge_hubs.begin(), bridge_hubs.end()), bridge_hubs.end());
    const std::size_t bridge_hub_limit = wide_puzzle ? 48 : 160;
    if (bridge_hubs.size() > bridge_hub_limit) bridge_hubs.resize(bridge_hub_limit);
    const std::size_t affine_bridge_limit = wide_puzzle ? 24 : 96;
    for (Value target : target_values) {
        std::size_t added = 0;
        for (Value hub : bridge_hubs) {
            if (added >= affine_bridge_limit || hub == 0 || hub == target) continue;
            for (Value q : q_values) {
                if (added >= affine_bridge_limit || q <= 1 || hub > puzzle.limit / q) continue;
                const Value product = hub * q;
                if (product == target) continue;
                const Value residue = target > product ? target - product : product - target;
                if (residue == 0 || available.contains(residue)) continue;
                const auto bridge = one_step_bridges.find(residue);
                if (bridge == one_step_bridges.end()) continue;
                if (product < residue && target < product) continue;
                std::unordered_set<Value> visiting;
                if (depends_on(graph, hub, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, q, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, bridge->second.left, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, bridge->second.right, target, visiting)) continue;
                AffineCandidate candidate{'R', target, hub, q, residue, product,
                                          target > product ? 1 : -1, 0.0,
                                          bridge->second.left, bridge->second.right, residue};
                candidate.residue_op = bridge->second.op;
                candidate.score = static_cast<double>(target_cost_hint(target)) - 3.0;
                result.push_back(candidate);
                ++added;
            }
        }
    }

    // The direct three-target identity a + b = c is the zero-bridge case of
    // the relation above.  It costs one instruction and can replace the
    // complete incumbent cone of c when a and b are already required.
    for (Value left : target_values) {
        for (Value right : target_values) {
            if (left >= right || left > puzzle.limit - right) continue;
            const Value sum = left + right;
            if (!targets.contains(sum)) continue;
            std::unordered_set<Value> visiting;
            if (depends_on(graph, left, sum, visiting)) continue;
            visiting.clear();
            if (depends_on(graph, right, sum, visiting)) continue;
            AffineCandidate candidate{'S', sum, left, right, 0, sum, 1, 0.0};
            candidate.score = static_cast<double>(target_cost_hint(sum)) - 1.0;
            result.push_back(candidate);
        }
    }

    // The q=1 affine case is useful beyond target pairs as well.  Reusing an
    // internal hub together with an existing residue can replace a private
    // target tail with one addition or subtraction.
    for (Value target : target_values) {
        for (Value hub : exact_pool) {
            if (hub == 0 || hub == target) continue;
            const Value residue = target > hub ? target - hub : hub - target;
            if (residue == 0 || !available.contains(residue)) continue;
            std::unordered_set<Value> visiting;
            if (depends_on(graph, hub, target, visiting)) continue;
            visiting.clear();
            if (depends_on(graph, residue, target, visiting)) continue;
            const std::size_t old_cost = target_cost_hint(target);
            result.push_back(AffineCandidate{'a', target, hub, 1, residue, hub, target > hub ? 1 : -1,
                                             static_cast<double>(old_cost) - 1.0});
        }
    }
    for (Value target : target_values) {
        for (Value anchor : exact_pool) {
            if (anchor <= 1 || anchor == target) continue;
            if (target % anchor == 0) {
                const Value q = target / anchor;
                if (q > 1 && available.contains(q)) {
                    std::unordered_set<Value> visiting;
                    if (!depends_on(graph, anchor, target, visiting)) {
                        visiting.clear();
                        if (!depends_on(graph, q, target, visiting)) {
                            const std::size_t old_cost = target_cost_hint(target);
                            result.push_back(AffineCandidate{'t', target, anchor, q, 0, target, 1,
                                                             static_cast<double>(old_cost) - 1.0});
                        }
                    }
                }
            }
            if (anchor % target == 0) {
                const Value q = anchor / target;
                if (q > 1 && available.contains(q)) {
                    std::unordered_set<Value> visiting;
                    if (!depends_on(graph, anchor, target, visiting)) {
                        visiting.clear();
                        if (!depends_on(graph, q, target, visiting)) {
                            const std::size_t old_cost = target_cost_hint(target);
                            result.push_back(AffineCandidate{'v', target, anchor, q, 0, anchor, 1,
                                                             static_cast<double>(old_cost) - 1.0});
                        }
                    }
                }
            }
        }
    }
    for (const auto& item : raw) {
        if (item.target_index >= target_values.size() || item.hub_index >= hubs.size() || item.q_index >= q_values.size()) continue;
        const Value target = target_values[item.target_index];
        const Value hub = hubs[item.hub_index];
        const Value q = q_values[item.q_index];
        if (q == 0) continue;
        if (item.form == 2 && target > puzzle.limit / q) continue;
        if (item.form != 2 && hub > puzzle.limit / q) continue;
        const Value product = item.form == 2 ? target * q : hub * q;
        if (!graph.recipes.contains(item.residue) || item.residue == 0 || product == target) continue;
        if (item.form == 2) {
            if (item.sign < 0 && hub <= item.residue) continue;
        } else if (item.sign < 0 && product <= item.residue) {
            continue;
        }
        std::unordered_set<Value> visiting;
        if (depends_on(graph, hub, target, visiting) || depends_on(graph, q, target, visiting) || depends_on(graph, item.residue, target, visiting)) continue;
        const std::size_t old_cost = target_cost_hint(target);
        const std::size_t new_cost = 1 + (graph.recipes.contains(product) ? 0 : 1);
        double score = static_cast<double>(old_cost) - static_cast<double>(new_cost);
        score += static_cast<double>(graph.recipes.contains(product) ? 5 : 0);
        score += static_cast<double>((q <= 16 ? 4 : 0) + (item.residue <= 100000 ? 2 : 0));
        result.push_back(AffineCandidate{item.form == 2 ? 'q' : 'm', target, hub, q, item.residue, product, item.sign, score});
    }

    // A two-product affine form can remove a target tail even when neither
    // product is stored yet:
    //
    //     target = (hub1*q1) +/- (hub2*q2)
    //
    // Keep this deliberately small.  One new product is already covered by
    // the ordinary affine form with the other product as its residue; this
    // family is only for the genuinely new two-product construction.
    struct ProductWitness { Value hub = 0; Value q = 0; };
    std::vector<Value> product_hubs;
    std::unordered_set<Value> product_hub_seen;
    for (Value start : puzzle.starts) {
        if (product_hub_seen.insert(start).second) product_hubs.push_back(start);
    }
    for (Value hub : hubs) {
        if (product_hub_seen.insert(hub).second) product_hubs.push_back(hub);
    }
    const std::size_t product_hub_limit = wide_puzzle ? 32 : 64;
    if (product_hubs.size() > product_hub_limit) product_hubs.resize(product_hub_limit);

    // Bilinear quotient nudge: T = q*m +/- r where m and r are already in
    // the pool, but q is a newly constructible one-step value.  The ordinary
    // affine family only accepts q values that already exist, so it misses
    // these depth-two quotients even when they remove a long target cone.
    const std::size_t bilinear_limit = wide_puzzle ? 24 : 64;
    for (Value target : target_values) {
        std::size_t added = 0;
        for (Value m : product_hubs) {
            if (added >= bilinear_limit || m <= 1 || m >= target) continue;
            const Value q0 = target / m;
            for (int side = 0; side < 2 && added < bilinear_limit; ++side) {
                const Value q = side == 0 ? q0 : q0 + 1;
                if (q <= 1 || q == target || q > puzzle.limit) continue;
                const auto q_bridge = one_step_bridges.find(q);
                if (q_bridge == one_step_bridges.end()) continue;
                if (q > puzzle.limit / m) continue;
                const Value product = q * m;
                if (product == target) continue;
                const Value residue = side == 0 ? target - product : product - target;
                if (residue == 0 || !available.contains(residue)) continue;
                if (side == 1 && product <= residue) continue;
                std::unordered_set<Value> visiting;
                if (depends_on(graph, m, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, residue, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, q_bridge->second.left, target, visiting)) continue;
                visiting.clear();
                if (depends_on(graph, q_bridge->second.right, target, visiting)) continue;
                AffineCandidate candidate{'W', target, m, q, residue, product,
                                          side == 0 ? 1 : -1, 0.0,
                                          q_bridge->second.left, q_bridge->second.right, q};
                candidate.residue_op = q_bridge->second.op;
                candidate.score = static_cast<double>(target_cost_hint(target)) - 3.0;
                result.push_back(candidate);
                ++added;
            }
        }
    }

    // Symmetric factorization: target = (hub1 +/- hub2) * q.  This is the
    // shared-base counterpart of the factored coefficient form above.
    const std::size_t factored_hub_limit = wide_puzzle ? 64 : 256;
    for (Value target : target_values) {
        std::size_t added = 0;
        for (std::size_t i = 0; i < product_hubs.size() && added < factored_hub_limit; ++i) {
            const Value left = product_hubs[i];
            if (left == 0) continue;
            for (std::size_t j = i; j < product_hubs.size() && added < factored_hub_limit; ++j) {
                const Value right = product_hubs[j];
                if (right == 0) continue;
                auto add_factored_hub = [&](Value combined, int sign) {
                    if (combined <= 1 || available.contains(combined)) return;
                    for (Value q : q_values) {
                        if (q <= 1 || combined > puzzle.limit / q || combined * q != target) continue;
                        std::unordered_set<Value> visiting;
                        if (depends_on(graph, left, target, visiting)) continue;
                        visiting.clear();
                        if (depends_on(graph, right, target, visiting)) continue;
                        visiting.clear();
                        if (depends_on(graph, q, target, visiting)) continue;
                        const std::size_t old_cost = target_cost_hint(target);
                        result.push_back(AffineCandidate{'h', target, left, q, 0, combined, sign,
                                                         static_cast<double>(old_cost) - 2.0, right, 0, 0});
                        ++added;
                        break;
                    }
                };
                if (left <= puzzle.limit - right) add_factored_hub(left + right, 1);
                if (right > left) add_factored_hub(right - left, -1);
            }
        }
    }

    // Factored coefficients are cheaper than building two independent
    // products: target = hub * (q1 +/- q2).  Only emit the case where the
    // coefficient itself is new; an existing coefficient is already covered
    // by the exact multiplication family above.
    const std::size_t coefficient_q_limit = std::min<std::size_t>(q_values.size(), wide_puzzle ? 16 : 32);
    for (Value target : target_values) {
        for (Value hub : product_hubs) {
            if (hub <= 1) continue;
            for (std::size_t i = 0; i < coefficient_q_limit; ++i) {
                const Value left = q_values[i];
                if (left <= 1) continue;
                for (std::size_t j = i; j < coefficient_q_limit; ++j) {
                    const Value right = q_values[j];
                    if (right <= 1) continue;
                    auto add_factored = [&](Value coefficient, int sign) {
                        if (coefficient <= 1 || available.contains(coefficient) || hub > puzzle.limit / coefficient ||
                            hub * coefficient != target) return;
                        std::unordered_set<Value> visiting;
                        if (depends_on(graph, hub, target, visiting)) return;
                        visiting.clear();
                        if (depends_on(graph, left, target, visiting)) return;
                        visiting.clear();
                        if (depends_on(graph, right, target, visiting)) return;
                        const std::size_t old_cost = target_cost_hint(target);
                        result.push_back(AffineCandidate{'f', target, hub, left, right, coefficient, sign,
                                                         static_cast<double>(old_cost) - 2.0, 0, right, 0});
                    };
                    if (left <= puzzle.limit - right) add_factored(left + right, 1);
                    if (j > i && right > left) add_factored(right - left, -1);
                }
            }
        }
    }
    std::unordered_map<Value, ProductWitness> products;
    for (Value hub : product_hubs) {
        if (hub <= 1) continue;
        for (Value q : q_values) {
            if (q <= 1 || hub > puzzle.limit / q) continue;
            const Value product = hub * q;
            if (product == 0 || product > puzzle.limit || graph.recipes.contains(product) || starts.contains(product)) continue;
            products.emplace(product, ProductWitness{hub, q});
        }
    }
    std::vector<Value> product_values;
    product_values.reserve(products.size());
    for (const auto& [value, _] : products) product_values.push_back(value);
    std::sort(product_values.begin(), product_values.end());
    const std::size_t binary_limit = wide_puzzle ? 128 : 512;
    for (Value target : target_values) {
        std::size_t added = 0;
        for (Value first_product : product_values) {
            if (added >= binary_limit) break;
            Value second_product = 0;
            int sign = 1;
            if (first_product < target) {
                second_product = target - first_product;
            } else if (first_product > target) {
                second_product = first_product - target;
                sign = -1;
            } else {
                continue;
            }
            const auto second_it = products.find(second_product);
            if (second_it == products.end() || second_product == first_product || second_product == target) continue;
            const auto first_it = products.find(first_product);
            if (first_it == products.end()) continue;
            const auto& first = first_it->second;
            const auto& second = second_it->second;
            std::unordered_set<Value> visiting;
            if (depends_on(graph, first.hub, target, visiting)) continue;
            visiting.clear();
            if (depends_on(graph, first.q, target, visiting)) continue;
            visiting.clear();
            if (depends_on(graph, second.hub, target, visiting)) continue;
            visiting.clear();
            if (depends_on(graph, second.q, target, visiting)) continue;
            const std::size_t old_cost = target_cost_hint(target);
            const double score = static_cast<double>(old_cost) - 3.0;
            result.push_back(AffineCandidate{'b', target, first.hub, first.q, second_product,
                                             first_product, sign, score, second.hub, second.q, second_product});
            ++added;
        }
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.target != b.target) return a.target < b.target;
        if (a.hub != b.hub) return a.hub < b.hub;
        if (a.q != b.q) return a.q < b.q;
        if (a.residue != b.residue) return a.residue < b.residue;
        if (a.sign != b.sign) return a.sign < b.sign;
        if (a.hub2 != b.hub2) return a.hub2 < b.hub2;
        if (a.q2 != b.q2) return a.q2 < b.q2;
        if (a.product2 != b.product2) return a.product2 < b.product2;
        if (a.residue_op != b.residue_op) return a.residue_op < b.residue_op;
        if (a.hub3 != b.hub3) return a.hub3 < b.hub3;
        if (a.q3 != b.q3) return a.q3 < b.q3;
        if (a.residue_op2 != b.residue_op2) return a.residue_op2 < b.residue_op2;
        return a.target_op < b.target_op;
    });
    result.erase(std::unique(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.form == b.form && a.target == b.target && a.hub == b.hub && a.q == b.q &&
               a.residue == b.residue && a.sign == b.sign && a.hub2 == b.hub2 &&
               a.q2 == b.q2 && a.product2 == b.product2 && a.residue_op == b.residue_op &&
               a.hub3 == b.hub3 && a.q3 == b.q3 && a.residue_op2 == b.residue_op2 &&
               a.target_op == b.target_op;
    }), result.end());
    return result;
}

struct BackwardStep {
    Value intermediate = 0;
    Recipe target_recipe;
};

static std::unordered_map<Value, Recipe> one_step_recipes(const Puzzle& puzzle, const std::vector<Value>& pool) {
    std::unordered_set<Value> in_pool(pool.begin(), pool.end());
    std::unordered_map<Value, Recipe> result;
    result.reserve(pool.size() * pool.size());
    for (Value left : pool) {
        for (Value right : pool) {
            Value value = 0;
            for (char op : {'+', '-', '*', '/'}) {
                if (!calculate(op, left, right, puzzle.limit, value) || in_pool.contains(value)) continue;
                result.emplace(value, Recipe{op, left, right});
            }
        }
    }
    return result;
}

static std::vector<BackwardStep> inverse_steps(const Puzzle& puzzle, Value goal,
                                               const std::vector<Value>& pool, std::size_t capacity) {
    std::unordered_set<Value> in_pool(pool.begin(), pool.end());
    std::unordered_set<Value> seen;
    std::vector<BackwardStep> result;
    result.reserve(std::min<std::size_t>(capacity, pool.size() * 4));
    auto add = [&](Value intermediate, Recipe recipe) {
        if (intermediate == 0 || intermediate > puzzle.limit || intermediate == goal || in_pool.contains(intermediate) ||
            !seen.insert(intermediate).second || result.size() >= capacity) return;
        result.push_back(BackwardStep{intermediate, recipe});
    };
    for (Value value : pool) {
        if (goal > value) add(goal - value, Recipe{'+', goal - value, value});
        if (goal <= puzzle.limit - value) add(goal + value, Recipe{'-', goal + value, value});
        if (value > goal) add(value - goal, Recipe{'-', value, value - goal});
        if (value > 1 && goal % value == 0) add(goal / value, Recipe{'*', goal / value, value});
        if (value > 0 && goal <= puzzle.limit / value) add(goal * value, Recipe{'/', goal * value, value});
        if (goal > 1 && value % goal == 0) add(value / goal, Recipe{'/', value, value / goal});
    }
    return result;
}

static std::optional<std::vector<std::pair<Value, Recipe>>> synthesize_chain(
    const Puzzle& puzzle, Value target, const std::vector<Value>& pool, std::mt19937_64& rng) {
    if (pool.size() < 2) return std::nullopt;
    const auto f1 = one_step_recipes(puzzle, pool);
    std::vector<std::vector<std::pair<Value, Recipe>>> chains;
    const auto direct = f1.find(target);
    if (direct != f1.end()) chains.push_back({{target, direct->second}});

    const auto first = inverse_steps(puzzle, target, pool, 48);
    for (const auto& step : first) {
        const auto mid = f1.find(step.intermediate);
        if (mid != f1.end()) chains.push_back({{step.intermediate, mid->second}, {target, step.target_recipe}});
    }
    for (const auto& step1 : first) {
        const auto second = inverse_steps(puzzle, step1.intermediate, pool, 32);
        for (const auto& step2 : second) {
            const auto mid = f1.find(step2.intermediate);
            if (mid == f1.end()) continue;
            chains.push_back({{step2.intermediate, mid->second},
                              {step1.intermediate, step2.target_recipe},
                              {target, step1.target_recipe}});
            if (chains.size() >= 48) break;
        }
        if (chains.size() >= 48) break;
    }

    // Depth four: walk two steps backward from the target, then solve the
    // first forward value from one pool value and one depth-one value. This
    // is the CPU counterpart of the GPU meet-in-the-middle construction.
    for (const auto& step1 : first) {
        const auto second = inverse_steps(puzzle, step1.intermediate, pool, 32);
        for (const auto& step2 : second) {
            std::optional<std::tuple<Value, Recipe, Recipe>> witness;
            for (Value pool_value : pool) {
                auto consider = [&](Value first_value, Recipe second_recipe) {
                    if (witness.has_value() || first_value == 0 || first_value > puzzle.limit) return;
                    const auto first_it = f1.find(first_value);
                    if (first_it != f1.end()) {
                        witness = std::make_tuple(first_value, first_it->second, second_recipe);
                    }
                };
                if (step2.intermediate > pool_value) {
                    consider(step2.intermediate - pool_value,
                             Recipe{'+', step2.intermediate - pool_value, pool_value});
                }
                if (step2.intermediate <= puzzle.limit - pool_value) {
                    consider(step2.intermediate + pool_value,
                             Recipe{'-', step2.intermediate + pool_value, pool_value});
                }
                if (pool_value > step2.intermediate) {
                    consider(pool_value - step2.intermediate,
                             Recipe{'-', pool_value, pool_value - step2.intermediate});
                }
                if (pool_value > 1 && step2.intermediate % pool_value == 0) {
                    consider(step2.intermediate / pool_value,
                             Recipe{'*', step2.intermediate / pool_value, pool_value});
                }
                if (pool_value > 0 && step2.intermediate <= puzzle.limit / pool_value) {
                    consider(step2.intermediate * pool_value,
                             Recipe{'/', step2.intermediate * pool_value, pool_value});
                }
                if (step2.intermediate > 1 && pool_value % step2.intermediate == 0) {
                    consider(pool_value / step2.intermediate,
                             Recipe{'/', pool_value, pool_value / step2.intermediate});
                }
            }
            if (!witness.has_value()) continue;
            const auto [first_value, first_recipe, second_recipe] = *witness;
            chains.push_back({{first_value, first_recipe},
                              {step2.intermediate, second_recipe},
                              {step1.intermediate, step2.target_recipe},
                              {target, step1.target_recipe}});
            if (chains.size() >= 64) break;
        }
        if (chains.size() >= 64) break;
    }

    // Depth five: keep the same backward peel but leave one more layer
    // between the pool and the target.  This is useful for the high-bit
    // independent rows whose incumbent private cone is often six or seven
    // values long.  The final forward meet still uses the precomputed depth-1
    // table, so the expensive branch is bounded by the capped inverse lists.
    if (chains.size() < 96) {
        for (const auto& step1 : first) {
            const auto second = inverse_steps(puzzle, step1.intermediate, pool, 24);
            for (const auto& step2 : second) {
                const auto third = inverse_steps(puzzle, step2.intermediate, pool, 16);
                for (const auto& step3 : third) {
                    std::optional<std::tuple<Value, Recipe, Recipe>> witness;
                    for (Value pool_value : pool) {
                        auto consider = [&](Value first_value, Recipe second_recipe) {
                            if (witness.has_value() || first_value == 0 || first_value > puzzle.limit) return;
                            const auto first_it = f1.find(first_value);
                            if (first_it != f1.end()) {
                                witness = std::make_tuple(first_value, first_it->second, second_recipe);
                            }
                        };
                        if (step3.intermediate > pool_value) {
                            consider(step3.intermediate - pool_value,
                                     Recipe{'+', step3.intermediate - pool_value, pool_value});
                        }
                        if (step3.intermediate <= puzzle.limit - pool_value) {
                            consider(step3.intermediate + pool_value,
                                     Recipe{'-', step3.intermediate + pool_value, pool_value});
                        }
                        if (pool_value > step3.intermediate) {
                            consider(pool_value - step3.intermediate,
                                     Recipe{'-', pool_value, pool_value - step3.intermediate});
                        }
                        if (pool_value > 1 && step3.intermediate % pool_value == 0) {
                            consider(step3.intermediate / pool_value,
                                     Recipe{'*', step3.intermediate / pool_value, pool_value});
                        }
                        if (pool_value > 0 && step3.intermediate <= puzzle.limit / pool_value) {
                            consider(step3.intermediate * pool_value,
                                     Recipe{'/', step3.intermediate * pool_value, pool_value});
                        }
                        if (step3.intermediate > 1 && pool_value % step3.intermediate == 0) {
                            consider(pool_value / step3.intermediate,
                                     Recipe{'/', pool_value, pool_value / step3.intermediate});
                        }
                    }
                    if (!witness.has_value()) continue;
                    const auto [first_value, first_recipe, second_recipe] = *witness;
                    chains.push_back({{first_value, first_recipe},
                                      {step3.intermediate, second_recipe},
                                      {step2.intermediate, step3.target_recipe},
                                      {step1.intermediate, step2.target_recipe},
                                      {target, step1.target_recipe}});
                    if (chains.size() >= 96) break;
                }
                if (chains.size() >= 96) break;
            }
            if (chains.size() >= 96) break;
        }
    }
    if (chains.empty()) return std::nullopt;
    std::shuffle(chains.begin(), chains.end(), rng);
    return chains.front();
}

static void collect_cone(const Graph& graph, Value value, std::unordered_set<Value>& out,
                         std::unordered_set<Value>& visiting) {
    if (!out.insert(value).second || !visiting.insert(value).second) return;
    const auto it = graph.recipes.find(value);
    if (it != graph.recipes.end() && it->second.op != 0) {
        collect_cone(graph, it->second.left, out, visiting);
        collect_cone(graph, it->second.right, out, visiting);
    }
    visiting.erase(value);
}

static std::optional<Program> try_cone_rewrite(const Puzzle& puzzle, const Graph& graph, const Program& current,
                                               std::mt19937_64& rng, int schedule_trials) {
    std::unordered_map<Value, std::size_t> costs;
    std::unordered_set<Value> cost_visiting;
    std::unordered_set<Value> starts(puzzle.starts.begin(), puzzle.starts.end());
    const auto private_cost = [&](Value target) {
        std::unordered_set<Value> target_cone;
        std::unordered_set<Value> visiting;
        collect_cone(graph, target, target_cone, visiting);
        std::unordered_set<Value> other_cone;
        for (Value other : puzzle.targets) {
            if (other == target) continue;
            collect_cone(graph, other, other_cone, visiting);
        }
        std::size_t count = 0;
        for (Value value : target_cone) {
            if (!starts.contains(value) && !other_cone.contains(value)) ++count;
        }
        return count;
    };
    std::vector<Value> targets = puzzle.targets;
    std::sort(targets.begin(), targets.end(), [&](Value a, Value b) {
        if (private_cost(a) != private_cost(b)) return private_cost(a) > private_cost(b);
        return recipe_cost(graph, a, costs, cost_visiting) > recipe_cost(graph, b, costs, cost_visiting);
    });
    std::optional<Program> best;
    const bool wide_puzzle = puzzle.targets.size() >= 30;
    const std::size_t target_limit = std::min<std::size_t>(targets.size(), wide_puzzle ? 1 : 2);
    const std::size_t pool_limit = wide_puzzle ? 192 : 256;
    const std::size_t first_limit = wide_puzzle ? 32 : 48;
    const std::size_t second_limit = wide_puzzle ? 16 : 32;
    const std::size_t chain_limit = wide_puzzle ? 16 : 48;
    for (std::size_t ti = 0; ti < target_limit; ++ti) {
        const Value target = targets[ti];
        if (!graph.recipes.contains(target)) continue;
        std::unordered_set<Value> target_cone;
        std::unordered_set<Value> visiting;
        collect_cone(graph, target, target_cone, visiting);
        std::unordered_set<Value> other_cone;
        for (std::size_t oi = 0; oi < targets.size(); ++oi) {
            if (oi == ti) continue;
            collect_cone(graph, targets[oi], other_cone, visiting);
        }
        if (other_cone.contains(target)) continue;

        Graph trimmed;
        for (const auto& [value, recipe] : graph.recipes) {
            if (target_cone.contains(value) && !other_cone.contains(value)) continue;
            trimmed.recipes.emplace(value, recipe);
        }
        std::vector<Value> pool;
        pool.reserve(trimmed.recipes.size());
        for (const auto& [value, _] : trimmed.recipes) pool.push_back(value);
        std::sort(pool.begin(), pool.end());
        pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
        if (pool.size() < 2) continue;
        if (pool.size() > pool_limit) {
            std::shuffle(pool.begin(), pool.end(), rng);
            pool.resize(pool_limit);
            for (Value start : puzzle.starts) pool.push_back(start);
            std::sort(pool.begin(), pool.end());
            pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
        }

        const auto f1 = one_step_recipes(puzzle, pool);
        std::vector<std::vector<std::pair<Value, Recipe>>> chains;
        const auto direct = f1.find(target);
        if (direct != f1.end()) chains.push_back({{target, direct->second}});

        const auto first = inverse_steps(puzzle, target, pool, first_limit);
        for (const auto& step : first) {
            const auto mid = f1.find(step.intermediate);
            if (mid != f1.end()) {
                chains.push_back({{step.intermediate, mid->second}, {target, step.target_recipe}});
            }
        }

        for (const auto& step1 : first) {
            const auto second = inverse_steps(puzzle, step1.intermediate, pool, second_limit);
            for (const auto& step2 : second) {
                const auto mid = f1.find(step2.intermediate);
                if (mid == f1.end()) continue;
                chains.push_back({{step2.intermediate, mid->second},
                                  {step1.intermediate, step2.target_recipe},
                                  {target, step1.target_recipe}});
                if (chains.size() >= chain_limit) break;
            }
            if (chains.size() >= chain_limit) break;
        }

        // Reuse the deeper meet-in-the-middle constructor as a final cone
        // candidate.  The shallow loops above are cheap enough for every
        // basin, while this four-instruction chain is tried only when the
        // scheduled cone pass is due.
        if (const auto synthesized = synthesize_chain(puzzle, target, pool, rng);
            synthesized.has_value()) {
            chains.push_back(*synthesized);
        }

        std::shuffle(chains.begin(), chains.end(), rng);
        for (const auto& chain : chains) {
            Graph trial = trimmed;
            bool valid = true;
            for (const auto& [value, recipe] : chain) {
                if (trial.recipes.contains(value) && trial.recipes.at(value).op != recipe.op) {
                    valid = false;
                    break;
                }
                trial.recipes[value] = recipe;
            }
            if (!valid) continue;
            auto scheduled = schedule_graph(puzzle, trial, std::max(1, schedule_trials / 2), rng);
            if (scheduled.has_value() && scheduled->size() < current.size() &&
                (!best.has_value() || scheduled->size() < best->size())) {
                best = std::move(scheduled);
            }
        }
    }
    return best;
}

static std::optional<Program> try_hub_demolition(const Puzzle& puzzle, const Graph& graph, const Program& current,
                                                std::mt19937_64& rng, int schedule_trials) {
    std::unordered_set<Value> starts(puzzle.starts.begin(), puzzle.starts.end());
    std::unordered_set<Value> targets(puzzle.targets.begin(), puzzle.targets.end());
    const bool wide_puzzle = puzzle.targets.size() >= 30;
    std::unordered_map<Value, int> target_use;
    std::unordered_set<Value> visiting;
    for (Value target : puzzle.targets) {
        std::unordered_set<Value> cone;
        collect_cone(graph, target, cone, visiting);
        for (Value value : cone) if (!starts.contains(value) && !targets.contains(value)) ++target_use[value];
    }
    std::vector<Value> hubs;
    for (const auto& [value, recipe] : graph.recipes) {
        if (recipe.op != 0 && !starts.contains(value) && !targets.contains(value) && target_use[value] > 0) hubs.push_back(value);
    }
    std::sort(hubs.begin(), hubs.end(), [&](Value a, Value b) {
        if (target_use[a] != target_use[b]) return target_use[a] > target_use[b];
        return a < b;
    });
    std::optional<Program> best;
    const std::size_t hub_limit = std::min<std::size_t>(hubs.size(), wide_puzzle ? 1 : 4);
    for (std::size_t hi = 0; hi < hub_limit; ++hi) {
        const Value hub = hubs[hi];
        std::unordered_set<Value> removed{hub};
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& [value, recipe] : graph.recipes) {
                if (removed.contains(value) || recipe.op == 0) continue;
                if (removed.contains(recipe.left) || removed.contains(recipe.right)) {
                    removed.insert(value);
                    changed = true;
                }
            }
        }
        Graph trial;
        for (const auto& [value, recipe] : graph.recipes) if (!removed.contains(value)) trial.recipes.emplace(value, recipe);

        std::vector<Value> missing;
        for (Value target : puzzle.targets) if (!starts.contains(target) && !trial.recipes.contains(target)) missing.push_back(target);
        std::sort(missing.begin(), missing.end());
        bool valid = true;
        for (Value target : missing) {
            std::vector<Value> pool;
            pool.reserve(trial.recipes.size());
            for (const auto& [value, _] : trial.recipes) pool.push_back(value);
            std::sort(pool.begin(), pool.end());
            pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
            const std::size_t pool_limit = wide_puzzle ? 96 : 256;
            if (pool.size() > pool_limit) {
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(pool_limit);
                for (Value start : puzzle.starts) pool.push_back(start);
                std::sort(pool.begin(), pool.end());
                pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
            }
            const auto chain = synthesize_chain(puzzle, target, pool, rng);
            if (!chain.has_value()) {
                valid = false;
                break;
            }
            for (const auto& [value, recipe] : *chain) {
                if (trial.recipes.contains(value) && trial.recipes.at(value).op != recipe.op) {
                    valid = false;
                    break;
                }
                trial.recipes[value] = recipe;
            }
            if (!valid) break;
        }
        if (!valid) continue;
        auto scheduled = schedule_graph(puzzle, trial, std::max(1, schedule_trials / (wide_puzzle ? 4 : 2)), rng);
        if (scheduled.has_value() && scheduled->size() < current.size() &&
            (!best.has_value() || scheduled->size() < best->size())) {
            best = std::move(scheduled);
        }
    }
    return best;
}

static bool apply_candidate(const Puzzle& puzzle, Graph& graph, const AffineCandidate& candidate) {
    if (candidate.hub == candidate.target || candidate.residue == candidate.target) return false;
    if (candidate.form == 'S') {
        Value sum = 0;
        if (!calculate('+', candidate.hub, candidate.q, puzzle.limit, sum) || sum != candidate.target) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) ||
            depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        graph.recipes[candidate.target] = Recipe{'+', candidate.hub, candidate.q};
        return true;
    }
    if (candidate.form == 'J') {
        const auto valid_op = [](char op) {
            return op == '+' || op == '-' || op == '*' || op == '/';
        };
        if (!valid_op(candidate.residue_op) || !valid_op(candidate.residue_op2)) return false;
        Value first = 0;
        Value residue = 0;
        if (!calculate(candidate.residue_op, candidate.hub2, candidate.q2, puzzle.limit, first)) return false;
        if (!calculate(candidate.residue_op2, candidate.hub3, candidate.q3, puzzle.limit, residue) ||
            first == 0 || residue != candidate.residue) return false;
        Value product = 0;
        if (candidate.q == 1) {
            if (candidate.product != candidate.hub) return false;
            product = candidate.hub;
        } else {
            if (candidate.hub > puzzle.limit / candidate.q) return false;
            product = candidate.hub * candidate.q;
            if (product != candidate.product) return false;
        }
        if (product == candidate.target || residue == candidate.target) return false;
        Value target = 0;
        if (!calculate(candidate.sign > 0 ? '+' : '-', product, residue, puzzle.limit, target) ||
            target != candidate.target) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) ||
            (candidate.q != 1 && depends_on(graph, candidate.q, candidate.target, visiting))) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting) ||
            depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub3, candidate.target, visiting) ||
            depends_on(graph, candidate.q3, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(first)) {
            graph.recipes[first] = Recipe{candidate.residue_op, candidate.hub2, candidate.q2};
        }
        if (!graph.recipes.contains(residue)) {
            graph.recipes[residue] = Recipe{candidate.residue_op2, candidate.hub3, candidate.q3};
        }
        if (candidate.q != 1 && !graph.recipes.contains(product)) {
            graph.recipes[product] = Recipe{'*', candidate.hub, candidate.q};
        }
        graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-', product, residue};
        return true;
    }
    if (candidate.form == 'G') {
        const auto valid_op = [](char op) {
            return op == '+' || op == '-' || op == '*' || op == '/';
        };
        if (!valid_op(candidate.residue_op) || !valid_op(candidate.residue_op2) ||
            !valid_op(candidate.target_op)) return false;
        Value first = 0;
        Value second = 0;
        if (!calculate(candidate.residue_op, candidate.hub2, candidate.q2, puzzle.limit, first) ||
            first != candidate.hub) return false;
        if (!calculate(candidate.residue_op2, candidate.hub3, candidate.q3, puzzle.limit, second) ||
            second != candidate.residue) return false;
        Value target = 0;
        if (!calculate(candidate.target_op, first, second, puzzle.limit, target) ||
            target != candidate.target || first == second || first == target || second == target) return false;
        std::unordered_set<Value> visiting;
        const auto depends = [&](Value value) {
            visiting.clear();
            return depends_on(graph, value, candidate.target, visiting);
        };
        if (depends(candidate.hub2) || depends(candidate.q2) ||
            depends(candidate.hub3) || depends(candidate.q3)) return false;
        if (!graph.recipes.contains(first)) {
            graph.recipes[first] = Recipe{candidate.residue_op, candidate.hub2, candidate.q2};
        }
        if (!graph.recipes.contains(second)) {
            graph.recipes[second] = Recipe{candidate.residue_op2, candidate.hub3, candidate.q3};
        }
        graph.recipes[candidate.target] = Recipe{candidate.target_op, first, second};
        return true;
    }
    if (candidate.form == 'R') {
        if (candidate.residue_op != '+' && candidate.residue_op != '-' &&
            candidate.residue_op != '*' && candidate.residue_op != '/') return false;
        Value bridge = 0;
        if (!calculate(candidate.residue_op, candidate.hub2, candidate.q2, puzzle.limit, bridge) ||
            bridge != candidate.residue || bridge != candidate.product2) return false;
        if (candidate.q <= 1 || candidate.hub > puzzle.limit / candidate.q) return false;
        const Value product = candidate.hub * candidate.q;
        if (product != candidate.product || product == candidate.target) return false;
        if (candidate.sign > 0) {
            if (product > puzzle.limit - bridge || product + bridge != candidate.target) return false;
        } else if (product <= bridge || product - bridge != candidate.target) {
            return false;
        }
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) ||
            depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting) ||
            depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(bridge)) graph.recipes[bridge] = Recipe{candidate.residue_op, candidate.hub2, candidate.q2};
        if (!graph.recipes.contains(product)) graph.recipes[product] = Recipe{'*', candidate.hub, candidate.q};
        graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-', product, bridge};
        return true;
    }
    if (candidate.form == 'D') {
        if (candidate.residue_op != '+' && candidate.residue_op != '-' &&
            candidate.residue_op != '*' && candidate.residue_op != '/') return false;
        Value bridge = 0;
        if (!calculate(candidate.residue_op, candidate.hub2, candidate.q2, puzzle.limit, bridge) ||
            bridge != candidate.residue || bridge != candidate.product2) return false;
        if (candidate.sign > 0) {
            if (candidate.hub > puzzle.limit - bridge || candidate.hub + bridge != candidate.target) return false;
        } else {
            if (candidate.hub <= bridge || candidate.hub - bridge != candidate.target) return false;
        }
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(bridge)) {
            graph.recipes[bridge] = Recipe{candidate.residue_op, candidate.hub2, candidate.q2};
        }
        graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-',
                                                 candidate.sign > 0 ? candidate.hub : candidate.hub,
                                                 bridge};
        return true;
    }
    if (candidate.form == 'W') {
        if (candidate.residue_op != '+' && candidate.residue_op != '-' &&
            candidate.residue_op != '*' && candidate.residue_op != '/') return false;
        Value quotient = 0;
        if (!calculate(candidate.residue_op, candidate.hub2, candidate.q2, puzzle.limit, quotient) ||
            quotient != candidate.q || quotient != candidate.product2 || quotient <= 1) return false;
        if (candidate.hub > puzzle.limit / quotient) return false;
        const Value product = candidate.hub * quotient;
        if (product != candidate.product) return false;
        if (candidate.sign > 0) {
            if (product > puzzle.limit - candidate.residue || product + candidate.residue != candidate.target) return false;
        } else if (product <= candidate.residue || product - candidate.residue != candidate.target) {
            return false;
        }
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.residue, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(quotient)) {
            graph.recipes[quotient] = Recipe{candidate.residue_op, candidate.hub2, candidate.q2};
        }
        if (!graph.recipes.contains(product)) {
            graph.recipes[product] = Recipe{'*', candidate.hub, quotient};
        }
        graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-', product, candidate.residue};
        return true;
    }
    if (candidate.form == 'T' || candidate.form == 'V') {
        if (candidate.residue_op != '+' && candidate.residue_op != '-' &&
            candidate.residue_op != '*' && candidate.residue_op != '/') return false;
        Value quotient = 0;
        if (!calculate(candidate.residue_op, candidate.hub2, candidate.q2, puzzle.limit, quotient) ||
            quotient != candidate.q || quotient != candidate.product2 || quotient <= 1) return false;
        if (candidate.form == 'T') {
            if (candidate.hub > puzzle.limit / quotient || candidate.hub * quotient != candidate.target) return false;
        } else {
            if (candidate.hub % quotient != 0 || candidate.hub / quotient != candidate.target) return false;
        }
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(quotient)) {
            graph.recipes[quotient] = Recipe{candidate.residue_op, candidate.hub2, candidate.q2};
        }
        graph.recipes[candidate.target] = Recipe{candidate.form == 'T' ? '*' : '/',
                                                 candidate.form == 'T' ? candidate.hub : candidate.hub,
                                                 quotient};
        return true;
    }
    if (candidate.form == 't') {
        if (candidate.q <= 1 || candidate.hub > puzzle.limit / candidate.q ||
            candidate.hub * candidate.q != candidate.target) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) ||
            depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        graph.recipes[candidate.target] = Recipe{'*', candidate.hub, candidate.q};
        return true;
    }
    if (candidate.form == 'v') {
        if (candidate.q <= 1 || candidate.hub % candidate.q != 0 ||
            candidate.hub / candidate.q != candidate.target) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) ||
            depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        graph.recipes[candidate.target] = Recipe{'/', candidate.hub, candidate.q};
        return true;
    }
    if (candidate.form == 'h') {
        if (candidate.q <= 1 || candidate.hub2 == 0) return false;
        Value combined = 0;
        if (candidate.sign > 0) {
            if (candidate.hub > puzzle.limit - candidate.hub2) return false;
            combined = candidate.hub + candidate.hub2;
        } else {
            if (candidate.hub2 <= candidate.hub) return false;
            combined = candidate.hub2 - candidate.hub;
        }
        if (combined != candidate.product || combined <= 1 || candidate.hub > puzzle.limit ||
            combined > puzzle.limit / candidate.q || combined * candidate.q != candidate.target) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(combined)) {
            graph.recipes[combined] = Recipe{candidate.sign > 0 ? '+' : '-',
                                             candidate.sign > 0 ? candidate.hub : candidate.hub2,
                                             candidate.sign > 0 ? candidate.hub2 : candidate.hub};
        }
        graph.recipes[candidate.target] = Recipe{'*', combined, candidate.q};
        return true;
    }
    if (candidate.form == 'f') {
        if (candidate.q <= 1 || candidate.q2 <= 1) return false;
        Value coefficient = 0;
        if (candidate.sign > 0) {
            if (candidate.q > puzzle.limit - candidate.q2) return false;
            coefficient = candidate.q + candidate.q2;
        } else {
            if (candidate.q2 <= candidate.q) return false;
            coefficient = candidate.q2 - candidate.q;
        }
        if (coefficient != candidate.product || coefficient <= 1 || candidate.hub > puzzle.limit / coefficient ||
            candidate.hub * coefficient != candidate.target) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(coefficient)) {
            graph.recipes[coefficient] = Recipe{candidate.sign > 0 ? '+' : '-',
                                                candidate.sign > 0 ? candidate.q : candidate.q2,
                                                candidate.sign > 0 ? candidate.q2 : candidate.q};
        }
        graph.recipes[candidate.target] = Recipe{'*', candidate.hub, coefficient};
        return true;
    }
    if (candidate.form == 'b') {
        if (candidate.q <= 1 || candidate.q2 <= 1 || candidate.hub > puzzle.limit / candidate.q ||
            candidate.hub2 > puzzle.limit / candidate.q2) return false;
        const Value first_product = candidate.hub * candidate.q;
        const Value second_product = candidate.hub2 * candidate.q2;
        if (first_product != candidate.product || second_product != candidate.product2 ||
            first_product == second_product || first_product == candidate.target ||
            second_product == candidate.target) return false;
        if (candidate.sign > 0) {
            if (first_product > puzzle.limit - second_product || first_product + second_product != candidate.target) return false;
        } else if (first_product <= second_product || first_product - second_product != candidate.target) {
            return false;
        }
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.hub2, candidate.target, visiting)) return false;
        visiting.clear();
        if (depends_on(graph, candidate.q2, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(first_product)) graph.recipes[first_product] = Recipe{'*', candidate.hub, candidate.q};
        if (!graph.recipes.contains(second_product)) graph.recipes[second_product] = Recipe{'*', candidate.hub2, candidate.q2};
        graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-', first_product, second_product};
        return true;
    }
    if (candidate.form == 'q') {
        if (candidate.q <= 1 || candidate.target > puzzle.limit / candidate.q ||
            candidate.product != candidate.target * candidate.q || candidate.product == candidate.target) return false;
        if (candidate.sign < 0 && candidate.hub <= candidate.residue) return false;
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) ||
            depends_on(graph, candidate.residue, candidate.target, visiting) ||
            depends_on(graph, candidate.q, candidate.target, visiting)) return false;
        if (!graph.recipes.contains(candidate.product)) {
            graph.recipes[candidate.product] = Recipe{candidate.sign > 0 ? '+' : '-', candidate.hub, candidate.residue};
        }
        graph.recipes[candidate.target] = Recipe{'/', candidate.product, candidate.q};
        return true;
    }
    if (candidate.q == 1) {
        std::unordered_set<Value> visiting;
        if (depends_on(graph, candidate.hub, candidate.target, visiting) || depends_on(graph, candidate.residue, candidate.target, visiting)) return false;
        graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-', candidate.hub, candidate.residue};
        return true;
    }
    if (candidate.q == candidate.target) return false;
    if (candidate.hub > puzzle.limit / candidate.q) return false;
    if (candidate.product != candidate.hub * candidate.q) return false;
    if (candidate.sign < 0 && candidate.product <= candidate.residue) return false;
    std::unordered_set<Value> visiting;
    if (depends_on(graph, candidate.product, candidate.target, visiting)) return false;
    if (!graph.recipes.contains(candidate.product)) graph.recipes[candidate.product] = Recipe{'*', candidate.hub, candidate.q};
    graph.recipes[candidate.target] = Recipe{candidate.sign > 0 ? '+' : '-', candidate.product, candidate.residue};
    return true;
}

static std::optional<Program> try_jump(const Puzzle& puzzle, const Graph& base, const std::vector<AffineCandidate>& candidates,
                                       std::mt19937_64& rng, int proposals, int schedule_trials) {
    if (candidates.empty()) return std::nullopt;
    std::uniform_int_distribution<std::size_t> pick(0, candidates.size() - 1);
    std::optional<Program> best;
    const int n = std::min<int>(proposals, 160);
    const std::size_t top_count = std::min<std::size_t>(candidates.size(), 256);
    const std::size_t explore_count = std::min<std::size_t>(candidates.size(), 64);
    std::uniform_int_distribution<std::size_t> pick_explore(0, explore_count - 1);
    // Keep most attempts on the high-value prefix, but reserve the tail for
    // genuinely random basin entries.  Previously every call with the normal
    // proposal budget selected only candidates [0, n), so a long search could
    // revisit the same polished identities forever and never inspect a lower-
    // ranked construction that becomes useful after another jump.
    const int ranked_attempts = proposals > 1 ? std::max(1, n * 3 / 4) : 0;
    for (int attempt = 0; attempt < n; ++attempt) {
        Graph graph = base;
        const bool ranked_single = proposals > 1 && attempt < ranked_attempts;
        const int count = ranked_single ? 1 : 1 + static_cast<int>(rng() % 3);
        bool changed = false;
        std::unordered_set<Value> touched;
        const std::size_t seed_index = ranked_single
            ? static_cast<std::size_t>(attempt)
            : (proposals == 1 ? pick_explore(rng) : pick(rng));
        const auto shares_scaffold = [](const AffineCandidate& a, const AffineCandidate& b) {
            if (a.hub == b.hub && a.q == b.q && a.q > 1) return true;
            if (a.product != 0 && a.product == b.product && a.q > 1 && b.q > 1) return true;
            if ((a.form == 'D' || a.form == 'T' || a.form == 'V' || a.form == 'W') &&
                (b.form == 'D' || b.form == 'T' || b.form == 'V' || b.form == 'W') &&
                a.product2 != 0 && a.product2 == b.product2 &&
                a.residue_op == b.residue_op) return true;
            if (a.form == 'b' && b.form == 'b' &&
                (a.product == b.product || a.product2 == b.product2 || a.product == b.product2 || a.product2 == b.product)) return true;
            return false;
        };
        const auto& seed = candidates[seed_index];
        for (int k = 0; k < count; ++k) {
            std::size_t index = seed_index;
            if (k > 0) {
                bool found_shared = false;
                const std::size_t scan_limit = std::min<std::size_t>(candidates.size(), top_count);
                for (std::size_t probe = 0; probe < scan_limit; ++probe) {
                    if (touched.contains(candidates[probe].target) || !shares_scaffold(seed, candidates[probe])) continue;
                    index = probe;
                    found_shared = true;
                    break;
                }
                if (!found_shared) index = proposals == 1 ? pick_explore(rng) : pick(rng);
            }
            const auto& candidate = candidates[index];
            if (!touched.insert(candidate.target).second) continue;
            const bool applied = apply_candidate(puzzle, graph, candidate);
            changed = applied || changed;
        }
        if (!changed) continue;
        auto program = schedule_graph(puzzle, graph, schedule_trials, rng);
        if (program.has_value() && (!best.has_value() || program->size() < best->size())) best = std::move(program);
    }
    return best;
}

static std::string json_program(const Program& program) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < program.size(); ++i) {
        if (i) out << ',';
        out << "[\"" << program[i].kind << "\"," << program[i].a << ',' << program[i].b << ',' << program[i].destination << ']';
    }
    out << ']';
    return out.str();
}

static std::string csv_quote(const std::string& value) {
    std::string result = "\"";
    for (char c : value) {
        if (c == '"') result += "\"\"";
        else result.push_back(c);
    }
    result.push_back('"');
    return result;
}

static void write_submission(const std::string& path, const std::vector<Puzzle>& puzzles,
                             const std::unordered_map<std::string, Program>& solutions) {
    const std::string temp = path + ".tmp";
    std::ofstream out(temp);
    if (!out) throw std::runtime_error("cannot write output: " + temp);
    out << "id,program\n";
    for (const auto& puzzle : puzzles) {
        const auto it = solutions.find(puzzle.id);
        if (it == solutions.end()) continue;
        out << puzzle.id << ',' << csv_quote(json_program(it->second)) << '\n';
    }
    out.close();
    std::remove(path.c_str());
    if (std::rename(temp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot replace output: " + path);
}

static std::vector<std::string> split_ids(const std::string& text) {
    std::vector<std::string> result;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto comma = text.find(',', start);
        result.push_back(trim(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return result;
}

static EngineOptions parse_options(int argc, char** argv) {
    EngineOptions options;
    auto take = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(argv[i]));
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--puzzles") options.puzzles_csv = take(i);
        else if (arg == "--best") options.best_csv = take(i);
        else if (arg == "--out") options.out_csv = take(i);
        else if (arg == "--pids") options.pids = take(i);
        else if (arg == "--seconds") options.seconds = parse_value(take(i));
        else if (arg == "--iterations") options.iterations = parse_value(take(i));
        else if (arg == "--seed") options.seed = parse_value(take(i));
        else if (arg == "--jump-width") options.jump_width = static_cast<int>(parse_value(take(i)));
        else if (arg == "--proposals") options.proposals_per_basin = static_cast<int>(parse_value(take(i)));
        else if (arg == "--schedule-trials") options.schedule_trials = static_cast<int>(parse_value(take(i)));
        else if (arg == "--candidate-cap") options.candidate_capacity = static_cast<std::size_t>(parse_value(take(i)));
        else if (arg == "--no-cuda") options.use_cuda = false;
        else if (arg == "--no-cone") options.use_cone = false;
        else if (arg == "--help") {
            std::cout << "santa_basin_hopper --puzzles puzzles.csv --best best.csv --out candidate.csv [--pids all|id,...] [--seconds 0] [--iterations 0]\n";
            std::exit(0);
        } else throw std::runtime_error("unknown option: " + arg);
    }
    if (options.puzzles_csv.empty() || options.best_csv.empty() || options.out_csv.empty()) throw std::runtime_error("--puzzles, --best and --out are required");
    return options;
}

int run_engine(const EngineOptions& options) {
    const auto puzzles = read_puzzles(options.puzzles_csv);
    auto solutions = read_submission(options.best_csv);
    std::unordered_set<std::string> selected;
    if (options.pids.empty() || options.pids == "all") {
        for (const auto& puzzle : puzzles) selected.insert(puzzle.id);
    } else {
        for (const auto& id : split_ids(options.pids)) selected.insert(id);
    }
    const auto deadline = options.seconds == 0 ? Clock::time_point::max() : Clock::now() + std::chrono::seconds(options.seconds);
    std::mt19937_64 rng(options.seed);
    std::uint64_t global_iterations = 0;
    std::uint64_t total_saved = 0;

    std::unordered_map<std::string, SearchState> states;
    for (const auto& puzzle : puzzles) {
        if (!selected.contains(puzzle.id)) continue;
        const auto solution_it = solutions.find(puzzle.id);
        if (solution_it == solutions.end() || !verify(puzzle, solution_it->second)) {
            std::cerr << puzzle.id << " skipped because the incumbent is invalid\n";
            continue;
        }
        states.emplace(puzzle.id, SearchState{solution_it->second, solution_it->second});
    }

    // One basin step is taken per puzzle before returning to the first one.
    // This keeps an unbounded search from spending the whole allocation on the
    // first row of the CSV and makes the time budget useful across all 1,000 puzzles.
    bool cycle_progress = true;
    while (cycle_progress && Clock::now() < deadline &&
           (options.iterations == 0 || global_iterations < options.iterations)) {
        cycle_progress = false;
        for (const auto& puzzle : puzzles) {
            if (Clock::now() >= deadline ||
                (options.iterations != 0 && global_iterations >= options.iterations)) break;
            const auto state_it = states.find(puzzle.id);
            if (state_it == states.end() || !state_it->second.active) continue;
            auto& state = state_it->second;
            const Graph graph = build_graph(puzzle, state.current);
            const auto candidates = make_candidates(puzzle, graph, options.candidate_capacity, options.use_cuda);
            if (candidates.empty()) {
                state.active = false;
                continue;
            }
            if (state.iterations == 0) {
                std::cout << puzzle.id << " basin candidates=" << candidates.size()
                          << " current=" << state.current.size() << '\n';
            }
            // The scheduler cost grows with the number of targets because
            // every proposal must order the complete reachable graph.  Scale
            // the number of proposals for unusually wide puzzles so one row
            // cannot monopolize the shared time budget; later cycles still
            // revisit it with the same basin mechanism.
            int basin_proposals = options.proposals_per_basin;
            int basin_trials = options.schedule_trials;
            if (puzzle.targets.size() >= 30) {
                basin_proposals = std::min(options.proposals_per_basin, 16);
                basin_trials = std::min(options.schedule_trials, 4);
            } else {
                basin_proposals = std::min(options.proposals_per_basin, 8);
                basin_trials = 1;
            }
            auto proposal = try_jump(puzzle, graph, candidates, rng, basin_proposals, basin_trials);
            ++global_iterations;
            ++state.iterations;
            cycle_progress = true;
            // Let the first pass through all puzzles stay bounded.  Cone and
            // hub demolition are deliberately deeper searches; starting them
            // on the first basin step can strand the fair scheduler on a
            // single large graph before the other puzzles are visited.
            const bool cone_due = options.use_cone && state.iterations > 1 &&
                state.iterations % 8 == 1;
            if (cone_due) {
                auto cone = try_cone_rewrite(puzzle, graph, state.current, rng, basin_trials);
                if (cone.has_value() && (!proposal.has_value() || cone->size() < proposal->size())) {
                    proposal = std::move(cone);
                }
            }
            const std::uint64_t demolition_period = puzzle.targets.size() >= 30 ? 64 : 32;
            if (options.use_cone && state.iterations > 1 && state.iterations % demolition_period == 1) {
                auto demolition = try_hub_demolition(puzzle, graph, state.current, rng, basin_trials);
                if (demolition.has_value() && (!proposal.has_value() || demolition->size() < proposal->size())) {
                    proposal = std::move(demolition);
                }
            }
            if (!proposal.has_value()) {
                state.temperature = std::max(0.25, state.temperature * 0.997);
                continue;
            }
            const auto delta = static_cast<long long>(proposal->size()) - static_cast<long long>(state.current.size());
            bool accept = delta <= 0;
            if (!accept && delta <= options.jump_width) {
                const double probability = std::exp(-static_cast<double>(delta) / state.temperature);
                accept = std::generate_canonical<double, 53>(rng) < probability;
            }
            // Keep the exploratory state close to its best program.  Without
            // this ceiling a sequence of accepted uphill moves can make the
            // recipe graph grow indefinitely even though the recorded best
            // score does not change, eventually making graph copies dominate
            // the search.
            const std::size_t basin_ceiling = state.best.size() +
                std::max<std::size_t>(8, static_cast<std::size_t>(std::max(1, options.jump_width)) * 4);
            if (proposal->size() > basin_ceiling) accept = false;
            if (accept) state.current = *proposal;
            if (proposal->size() < state.best.size()) {
                const std::size_t previous_best = state.best.size();
                state.best = *proposal;
                solutions[puzzle.id] = state.best;
                total_saved += previous_best - state.best.size();
                write_submission(options.out_csv, puzzles, solutions);
                std::cout << puzzle.id << " improved " << previous_best << " -> " << state.best.size()
                          << " total=" << [&] { std::size_t total = 0; for (const auto& [_, program] : solutions) total += program.size(); return total; }()
                          << " candidates=" << candidates.size() << " iteration=" << state.iterations << '\n';
            }
            state.temperature = std::max(0.25, state.temperature * 0.9995);
            if (state.temperature <= 0.26 && (state.iterations % 32 == 0)) state.temperature = 1.25;
        }
    }

    for (const auto& puzzle : puzzles) {
        const auto state_it = states.find(puzzle.id);
        if (state_it == states.end()) continue;
        const auto& state = state_it->second;
        solutions[puzzle.id] = state.best;
        std::cout << puzzle.id << " finished base=" << state.current.size() << " best=" << state.best.size()
                  << " iterations=" << state.iterations << '\n';
    }
    write_submission(options.out_csv, puzzles, solutions);
    std::size_t total = 0;
    for (const auto& [_, program] : solutions) total += program.size();
    std::cout << "finished total=" << total << " iterations=" << global_iterations << " saved=" << total_saved << '\n';
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        return santa_native::run_engine(santa_native::parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
