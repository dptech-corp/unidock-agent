//
// The engine's config parser: parse_config (the YAML of the ud2 binary, every read that bin/unidock/main.cpp made
// until plan step 5, in its order) and param_from_args (the argument handling of api/python/pipeline.cpp). See
// parse.h. The DockParam fields and the SearchPolicy that mirrors some of them are set through the set_* helpers,
// so the two never disagree.
//

#include "config/parse.h"
#include "search/center_sampling.h"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>
#include <spdlog/spdlog.h>

// ===================== shared helpers =====================

BiasType bias_type_from_name(const std::string& bias){
    if (bias == "no"){
        return BT_NO;
    } else if (bias == "pos"){
        return BT_POS;
    } else if (bias == "align"){
        return BT_ALIGN;
    } else if (bias == "receptor_hbond"){
        return BT_RECEPTOR_HBOND;
    } else if (bias == "receptor_cation_pi") {
        return BT_RECEPTOR_CATION_PI;
    } else if (bias == "receptor_pi_pi") {
        return BT_RECEPTOR_PI_PI;
    }
    throw std::invalid_argument("Unsupported bias '" + bias + "' (expected no, pos, align, receptor_hbond, receptor_cation_pi or receptor_pi_pi)");
}

static void update_template_hydrogen_policy(DockParam& dp){
    // Receptor sites impose no template coordinates on ligand H.
    dp.policy.keep_template_hydrogens =
        dp.policy.static_root || dp.bias_type == BT_ALIGN || dp.bias_type == BT_POS;
}

void set_bias(DockParam& dp, BiasType type, Real k){
    dp.bias_type = type;
    dp.bias_k = k;
    update_template_hydrogen_policy(dp);
}

void set_constraint_docking(DockParam& dp, bool constraint_docking){
    dp.constraint_docking = constraint_docking;
    dp.policy.static_root = constraint_docking;
    update_template_hydrogen_policy(dp);
}

void set_randomize(DockParam& dp, bool randomize){
    dp.randomize = randomize;
    dp.policy.randomize = randomize;
}

void set_score_task(DockParam& dp){
    dp.fixed_pose_scoring = dp.ff_minimize_steps == 0;
    set_randomize(dp, false);
    dp.exhaustiveness = dp.selected_poses.empty() ? 1 : dp.num_pose;
    dp.mc_steps = 0;
    dp.opt_steps = 0;
    dp.refine_steps = 0;
    dp.num_pose = dp.exhaustiveness;
    dp.energy_range = 999;
    dp.rmsd_limit = 999;
}

void set_tor_lib(DockParam& dp, bool use_tor_lib){
    dp.policy.use_torsion_ranges = use_tor_lib;
}

/// Scoring-function term weights. The defaults are the fitted sets (model.h default_*_weights):
///   Settings.score_weights    : the search set (Monte Carlo + local optimisation)
///   Settings.rescore_weights  : the pose pass that orders the output poses (vina_pose_score)
///   Settings.affinity_weights : the reported affinity (vina_affinity_score)
/// Each YAML block overrides single keys of its set; the other keys keep the default.
/// Keys: gauss1, gauss2, repulsion, hydrophobic, hbond, intra, elec, elec_charged_scale,
///       polar_env, arom_contact, torsion_strain.
static void read_weights(const YAML::Node& sw, VinaWeights& w){
    if (sw["gauss1"]) w.gauss1 = sw["gauss1"].as<Real>();
    if (sw["gauss2"]) w.gauss2 = sw["gauss2"].as<Real>();
    if (sw["repulsion"]) w.repulsion = sw["repulsion"].as<Real>();
    if (sw["hydrophobic"]) w.hydrophobic = sw["hydrophobic"].as<Real>();
    if (sw["hbond"]) w.hbond = sw["hbond"].as<Real>();
    if (sw["intra"]) w.intra = sw["intra"].as<Real>();
    if (sw["elec"]) w.elec = sw["elec"].as<Real>();
    if (sw["elec_charged_scale"]) w.elec_charged_scale = sw["elec_charged_scale"].as<Real>();
    if (sw["polar_env"]) w.polar_env = sw["polar_env"].as<Real>();
    if (sw["arom_contact"]) w.arom_contact = sw["arom_contact"].as<Real>();
    if (sw["torsion_strain"]) w.torsion_strain = sw["torsion_strain"].as<Real>();
}

static void log_weights(const char* label, const VinaWeights& w){
    spdlog::info("{}: gauss1 {} gauss2 {} repulsion {} hydrophobic {} hbond {} intra {} elec {} "
                 "elec_charged_scale {} polar_env {} arom_contact {} torsion_strain {}",
                 label, w.gauss1, w.gauss2, w.repulsion, w.hydrophobic, w.hbond, w.intra, w.elec,
                 w.elec_charged_scale, w.polar_env, w.arom_contact, w.torsion_strain);
}

static const char* bias_name(BiasType type){
    if (type == BT_RECEPTOR_COMBINED) return "receptor_combined";
    if (type == BT_RECEPTOR_PI_PI) return "receptor_pi_pi";
    if (type == BT_RECEPTOR_CATION_PI) return "receptor_cation_pi";
    if (type == BT_RECEPTOR_HBOND) return "receptor_hbond";
    return type == BT_ALIGN ? "align" : (type == BT_POS ? "pos" : "no");
}

/// The resolved bias block, logged at start like the weight sets (the ring parameters apply to ring rows only).
static void log_bias(const DockParam& dp){
    spdlog::info("Bias: type {} k {} ring k {} s {} d0 {}", bias_name(dp.bias_type), dp.bias_k,
                 dp.ring_bias.k, dp.ring_bias.s, dp.ring_bias.d0);
    if (dp.bias_type != BT_NO) {
        const auto& s = dp.bias_stages;
        spdlog::info("Bias stages: search={} rescore={} refinement={} ranking={}",
                     s.search, s.rescore, s.refinement, s.ranking);
        if (dp.bias_type == BT_RECEPTOR_COMBINED) {
            spdlog::info("Bias weights: receptor_hbond k={} refinement_bias_k={} {} k={} refinement_bias_k={}",
                         dp.bias_k, s.refinement_k(dp.bias_k),
                         dp.aromatic_sites.empty() ? "receptor_cation_pi" : "receptor_pi_pi",
                         dp.pi_k, dp.pi_refine_weight());
            return;
        }
        spdlog::info("Bias weights: base_k={} refinement_bias_k={} source={}", dp.bias_k,
                     s.refinement_k(dp.bias_k), !s.refinement ? "disabled" :
                     (s.refinement_bias_k ? "explicit" : "inherited"));
    }
}

static BiasStages read_bias_stages(const YAML::Node& block) {
    auto flag = [&](const char* name, bool fallback) {
        if (!block[name]) return fallback;
        try {
            return block[name].as<bool>();
        } catch (const YAML::Exception&) {
            throw std::invalid_argument(std::string("bias.") + name + " must be a boolean");
        }
    };
    BiasStages stages;
    stages.search = flag("search", true);
    stages.rescore = flag("rescore", stages.search);
    stages.refinement = flag("refinement", true);
    stages.ranking = flag("ranking", true);
    if (const auto value = block["refinement_bias_k"]) {
        const double k = value.as<double>(-1.0);
        if (!std::isfinite(k) || k < 0 || k > std::numeric_limits<Real>::max() ||
            (k > 0 && static_cast<Real>(k) == 0)) {
            throw std::invalid_argument("bias.refinement_bias_k must be a finite nonnegative number in range");
        }
        stages.refinement_bias_k = static_cast<Real>(k);
    }
    return stages;
}

static std::pair<std::string,std::string> read_hbond_site(const YAML::Node& site) {
    if (!site.IsMap() || site["donor"].IsDefined() == site["acceptor"].IsDefined())
        throw std::invalid_argument("Each receptor_hbond site requires exactly one donor or acceptor");
    const bool donor = site["donor"].IsDefined();
    const auto value = site[donor ? "donor" : "acceptor"];
    if (!value.IsScalar())
        throw std::invalid_argument("Expected a receptor_hbond site selector string");
    const auto spec = value.as<std::string>();
    const auto separators = std::count(spec.begin(), spec.end(), ':');
    if ((separators != 3 && !(donor && separators == 4)) ||
        spec.front() == ':' || spec.back() == ':' || spec.find("::") != std::string::npos)
        throw std::invalid_argument("Expected chain:resid:resname:atom (optional :hydrogen for donor)");
    return {donor ? spec : "", donor ? "" : spec};
}

static void read_cation_pi_bias(const YAML::Node& block, DockParam& dp, Real k, Real refine_k) {
    if (!block || !block["sites"].IsSequence() || !block["sites"].size() ||
        block["sites"].size() > MAX_CATION_SITES)
        throw std::invalid_argument("receptor_cation_pi requires 1 to 8 cation sites");
    static const std::set<std::string> keys = {"type", "sites", "aggregation", "k", "refinement_bias_k",
                                               "search", "rescore", "refinement", "ranking"};
    for (const auto& item : block)
        if (!item.first.IsScalar() || !keys.count(item.first.Scalar()))
            throw std::invalid_argument("Unsupported option in receptor_cation_pi bias");
    const auto mode = block["aggregation"];
    if (mode && (!mode.IsScalar() || (mode.Scalar() != "sum" && mode.Scalar() != "max")))
        throw std::invalid_argument("bias.aggregation must be sum or max");
    dp.cation_max = mode && mode.Scalar() == "max";
    std::set<std::string> seen;
    for (const auto& entry : block["sites"]) {
        if (!entry.IsMap() || entry.size() != 1 || !entry["cation"].IsScalar())
            throw std::invalid_argument("Expected one cation selector per site");
        const auto spec = entry["cation"].Scalar();
        const size_t a = spec.find(':'), b = spec.rfind(':');
        if (!a || a == b || spec.find_first_of(" \t\n\r") != std::string::npos ||
            (spec.substr(b+1) != "ARG" && spec.substr(b+1) != "LYS"))
            throw std::invalid_argument("Expected CHAIN:RESID:ARG or CHAIN:RESID:LYS");
        int resid;
        const auto value = std::from_chars(spec.data()+a+1, spec.data()+b, resid);
        if (value.ec != std::errc{} || value.ptr != spec.data()+b)
            throw std::invalid_argument("Invalid cation selector: " + spec);
        if (!seen.insert(spec.substr(0,a+1) + std::to_string(resid) + spec.substr(b)).second)
            throw std::invalid_argument("Duplicate receptor cation: " + spec);
        dp.cation_sites.push_back(spec);
    }
    const size_t rewards = dp.cation_max ? 1 : dp.cation_sites.size();
    const Real limit = std::numeric_limits<Real>::max() / (Real(120)*rewards);
    if (!std::isfinite(k) || k < 0 || k > limit || refine_k > limit)
        throw std::invalid_argument("receptor_cation_pi requires finite nonnegative weights in range");
}

static void read_pi_pi_bias(const YAML::Node& block, DockParam& dp, Real k, Real refine_k) {
    if (!block || !block["sites"].IsSequence() || !block["sites"].size() ||
        block["sites"].size() > MAX_AROMATIC_SITES)
        throw std::invalid_argument("receptor_pi_pi requires 1 to 8 aromatic sites");
    static const std::set<std::string> keys = {"type", "sites", "aggregation", "k", "refinement_bias_k",
                                               "search", "rescore", "refinement", "ranking"};
    for (const auto& item : block)
        if (!item.first.IsScalar() || !keys.count(item.first.Scalar()))
            throw std::invalid_argument("Unsupported option in receptor_pi_pi bias");
    const auto mode = block["aggregation"];
    if (mode && (!mode.IsScalar() || (mode.Scalar() != "sum" && mode.Scalar() != "max")))
        throw std::invalid_argument("bias.aggregation must be sum or max");
    dp.aromatic_max = mode && mode.Scalar() == "max";
    std::set<std::string> seen;
    for (const auto& entry : block["sites"]) {
        if (!entry.IsMap() || entry.size() > 2 || !entry["aromatic"].IsScalar() ||
            (entry.size() == 2 && !entry["geometry"]))
            throw std::invalid_argument("Expected one aromatic selector per site");
        const auto spec = entry["aromatic"].Scalar();
        const size_t a = spec.find(':'), b = spec.rfind(':');
        if (!a || a == b || spec.find_first_of(" \t\n\r") != std::string::npos ||
            (spec.substr(b+1) != "PHE" && spec.substr(b+1) != "TYR" &&
             spec.substr(b+1) != "TRP" && spec.substr(b+1) != "HIS"))
            throw std::invalid_argument("Expected CHAIN:RESID:RESNAME for PHE, TYR, TRP or neutral HIS");
        int resid;
        const auto value = std::from_chars(spec.data()+a+1, spec.data()+b, resid);
        if (value.ec != std::errc{} || value.ptr != spec.data()+b)
            throw std::invalid_argument("Invalid aromatic selector: " + spec);
        if (!seen.insert(spec.substr(0,a+1) + std::to_string(resid) + spec.substr(b)).second)
            throw std::invalid_argument("Duplicate receptor aromatic: " + spec);
        PiGeometry geometry = PI_AUTO;
        if (const auto option = entry["geometry"]) {
            if (!option.IsScalar()) throw std::invalid_argument("Expected a geometry name");
            if (option.Scalar() == "parallel") geometry = PI_PARALLEL;
            else if (option.Scalar() == "t_shaped") geometry = PI_T_SHAPED;
            else if (option.Scalar() != "auto")
                throw std::invalid_argument("Expected geometry auto, parallel or t_shaped");
        }
        dp.aromatic_sites.emplace_back(spec, geometry);
    }
    const size_t rewards = dp.aromatic_max ? 1 : dp.aromatic_sites.size();
    const Real limit = std::numeric_limits<Real>::max() / (Real(120)*rewards);
    if (!std::isfinite(k) || k < 0 || k > limit || refine_k > limit)
        throw std::invalid_argument("receptor_pi_pi requires finite nonnegative weights in range");
}

static void read_hbond_bias(const YAML::Node& block, DockParam& dp) {
    if (!block || block["ring"] || block["template_sdf"])
        throw std::invalid_argument("receptor_hbond requires a bias block without ring or template settings");
    const auto sites = block["sites"];
    if (sites) {
        if (block["donor"] || block["acceptor"] || !sites.IsSequence() ||
            sites.size() == 0 || sites.size() > MAX_HBOND_SITES)
            throw std::invalid_argument("bias.sites requires 1 to " + std::to_string(MAX_HBOND_SITES) +
                                        " sites without top-level donor or acceptor");
        const auto aggregation = block["aggregation"];
        if (aggregation) {
            if (!aggregation.IsScalar() || (aggregation.Scalar() != "sum" && aggregation.Scalar() != "max"))
                throw std::invalid_argument("bias.aggregation must be sum or max");
            dp.hbond_max = aggregation.Scalar() == "max";
        }
        std::set<std::string> seen;
        for (size_t i=0; i<sites.size(); ++i) {
            const auto entry = sites[i];
            if (!entry.IsMap() || entry.size() != 1)
                throw std::invalid_argument("Each bias.sites entry must contain one donor or acceptor only");
            const auto site = read_hbond_site(entry);
            const auto& spec = site.first.empty() ? site.second : site.first;
            const auto heavy = std::count(spec.begin(),spec.end(),':') == 4 ?
                spec.substr(0,spec.rfind(':')) : spec;
            if (!seen.insert(heavy).second)
                throw std::invalid_argument("Duplicate receptor_hbond heavy atom: " + heavy);
            dp.hbond_sites.push_back(site);
        }
    } else {
        if (block["aggregation"]) throw std::invalid_argument("bias.aggregation requires bias.sites");
        const auto site = read_hbond_site(block);
        dp.hbond_donor = site.first;
        dp.hbond_acceptor = site.second;
    }
    const size_t rewards = dp.hbond_max || dp.hbond_sites.empty() ? 1 : dp.hbond_sites.size();
    const Real limit = std::numeric_limits<Real>::max() / (Real(120) * rewards);
    if (!std::isfinite(dp.bias_k) || dp.bias_k < 0 || dp.bias_k > limit ||
        dp.bias_stages.refinement_bias_k.value_or(0) > limit)
        throw std::invalid_argument("receptor_hbond requires finite nonnegative weights in range for all sites");
}

// yaml-cpp lookup otherwise takes the first occurrence, while some launchers
// silently keep the last. Check the original mappings before looking up a key.
static void check_bias_keys(const YAML::Node& node, int depth = 0) {
    if (depth > 8) throw std::invalid_argument("Invalid nesting in bias block");
    if (node.IsSequence()) {
        for (const auto& child : node) check_bias_keys(child, depth+1);
    } else if (node.IsMap()) {
        std::set<std::string> seen;
        for (const auto& item : node) {
            if (!item.first.IsScalar()) throw std::invalid_argument("Expected a string key in bias");
            const auto key = item.first.Scalar();
            const bool inside = depth > 0 || key == "bias";
            if ((inside || key == "bias_k") && !seen.insert(key).second)
                throw std::invalid_argument("Duplicate bias key: " + key);
            if (inside) check_bias_keys(item.second, depth+1);
        }
    }
}

static void read_combined_bias(const YAML::Node& block, DockParam& dp) {
    static const std::set<std::string> global = {"terms", "search", "rescore", "refinement", "ranking"};
    static const std::set<std::string> fields = {"type", "sites", "aggregation", "k", "refinement_bias_k"};
    for (const auto& item : block)
        if (!global.count(item.first.Scalar()))
            throw std::invalid_argument("Only stage flags can accompany bias.terms");
    const auto terms = block["terms"];
    if (!terms.IsSequence() || terms.size() != 2)
        throw std::invalid_argument("bias.terms requires one receptor_hbond and one receptor_cation_pi or receptor_pi_pi term");
    dp.bias_stages = read_bias_stages(block);
    std::set<std::string> seen;
    for (const auto& term : terms) {
        if (!term.IsMap() || !term["type"] || !term["type"].IsScalar() || !term["sites"] || !term["k"])
            throw std::invalid_argument("Each bias term requires type, sites and k");
        for (const auto& item : term)
            if (!fields.count(item.first.Scalar()))
                throw std::invalid_argument("Invalid bias term option: " + item.first.Scalar());
        const auto name = term["type"].Scalar();
        if (!seen.insert(name).second) throw std::invalid_argument("Duplicate bias term: " + name);
        const double k = term["k"].as<double>(-1);
        if (!std::isfinite(k) || k < 0 || k > std::numeric_limits<Real>::max() ||
            (k > 0 && static_cast<Real>(k) == 0))
            throw std::invalid_argument("Each bias term requires finite nonnegative k in range");
        const auto refine = read_bias_stages(term).refinement_bias_k;
        if (name == "receptor_hbond") {
            dp.bias_k = static_cast<Real>(k);
            dp.bias_stages.refinement_bias_k = refine;
            read_hbond_bias(term, dp);
        } else if (name == "receptor_cation_pi" || name == "receptor_pi_pi") {
            dp.pi_k = static_cast<Real>(k);
            dp.pi_refinement_k = refine;
            if (name == "receptor_pi_pi") read_pi_pi_bias(term, dp, dp.pi_k, refine.value_or(0));
            else read_cation_pi_bias(term, dp, dp.pi_k, refine.value_or(0));
        } else {
            throw std::invalid_argument("Unsupported receptor bias term: " + name);
        }
    }
    if (!seen.count("receptor_hbond"))
        throw std::invalid_argument("Combined receptor terms require receptor_hbond");
    // Separate range checks do not guarantee that the sum fits in Real.
    const auto check_total = [&](Real hb, Real pi) {
        const double h = dp.hbond_max ? 1 : dp.hbond_sites.size();
        const double p = dp.aromatic_sites.empty() ? (dp.cation_max ? 1 : dp.cation_sites.size())
                                                   : (dp.aromatic_max ? 1 : dp.aromatic_sites.size());
        if (120.0 * (h * hb + p * pi) > std::numeric_limits<Real>::max())
            throw std::invalid_argument("Combined bias reward exceeds the numeric range");
    };
    check_total(dp.bias_k, dp.pi_k);
    check_total(dp.bias_stages.refinement_bias_k.value_or(dp.bias_k),
                dp.pi_refinement_k.value_or(dp.pi_k));
    set_bias(dp, BT_RECEPTOR_COMBINED, dp.bias_k);
}

/// The optional sub-block `bias: {ring: {k, s, d0}}` of the aromatic-ring bias (ext/bias/ring_term.h): each key given
/// overrides the default of RingBiasParams (RING_BIAS_K / _S / _D0: 30, 3, 1). Exits (critical) on a block that is
/// not a map or an unreadable value, as for the other items.
static void read_ring_bias_params(const YAML::Node& ring, RingBiasParams& p){
    if (!ring.IsMap()){
        spdlog::critical("The ring block of bias must be a map: bias: {{ring: {{k: <number>, s: <number>, d0: <number>}}}}");
        exit(1);
    }
    for (const auto& item : {std::make_pair("k", &p.k), std::make_pair("s", &p.s), std::make_pair("d0", &p.d0)}){
        if (!ring[item.first]) continue;
        try {
            *item.second = ring[item.first].as<Real>();
        } catch (const YAML::Exception& e) {
            spdlog::critical("Failed to read config item bias.ring.{}: {}", item.first, e.what());
            exit(1);
        }
    }
}


// ===================== the YAML of the binary =====================

template<typename T>
static T get_config_with_err(const YAML::Node& config, const std::string& section, const std::string& key,
                             const T& default_value = T()) {
    try {
        if (!config[section] || !config[section][key]) {
            spdlog::warn("Config item {}.{} doesn't exist, using default value", section, key);
            return default_value;
        }
        return config[section][key].as<T>();
    } catch (const YAML::Exception& e) {
        spdlog::critical("Failed to read config item {}.{}: {}", section, key, e.what());
        exit(1);
    }
}

static void set_refine_top_k(DockParam& dp, int limit){
    if (limit < -1)
        throw std::invalid_argument("refine_top_k must be -1 (all), 0 (off), or a positive integer");
    dp.refine_top_k = limit;
}

// Experimental CLI path only. Validate the resolved settings so no preset or
// task override can silently change the requested population search.
static void parse_population(const YAML::Node& config, const std::string& task,
                             const std::string& search_mode, DockParam& dp){
    if (config["Advanced"] && config["Advanced"]["population_evaluations"]){
        dp.population_evaluations = config["Advanced"]["population_evaluations"].as<int>(0);
        if (dp.population_evaluations < 2 || dp.population_evaluations > 512)
            throw std::invalid_argument("Advanced.population_evaluations must be an integer from 2 to 512");
    }
    if (!config["Settings"]["population_search"]) return;
    const auto mode = config["Settings"]["population_search"].as<std::string>("");
    if (mode == "off") return;
    if (mode == "diverse") dp.population_search = 1;
    else if (mode == "score") dp.population_search = 2;
    else if (mode == "random") dp.population_search = 3;
    else throw std::invalid_argument("Settings.population_search must be off, diverse, score or random");

    if (task != "screen" || search_mode != "free" || dp.fixed_pose_scoring || !dp.selected_poses.empty())
        throw std::invalid_argument("population_search requires task=screen, search_mode=free and no selected_poses");
    if (dp.constraint_docking || !dp.randomize || dp.policy.use_torsion_ranges)
        throw std::invalid_argument("population_search requires randomized unconstrained docking and tor_lib=false");
    if (dp.bias_type != BT_NO && dp.bias_type != BT_ALIGN && dp.bias_type != BT_RECEPTOR_HBOND &&
        dp.bias_type != BT_RECEPTOR_CATION_PI && dp.bias_type != BT_RECEPTOR_PI_PI &&
        dp.bias_type != BT_RECEPTOR_COMBINED)
        throw std::invalid_argument("population_search supports only no bias, atom-only align or receptor guidance");
    if (dp.bias_type == BT_ALIGN) {
        if (!std::isfinite(dp.bias_k))
            throw std::invalid_argument("population_search requires a finite align bias strength");
        if (config["bias"] && config["bias"]["ring"])
            throw std::invalid_argument("population_search does not support bias.ring");
    }
    if (!dp.use_grid)
        throw std::invalid_argument("population_search requires use_grid=true");
    if (!DockParam::valid_population_width(dp.exhaustiveness) ||
        dp.mc_steps < 1 || dp.mc_steps > 20 || dp.opt_steps <= 0)
        throw std::invalid_argument("population_search requires exhaustiveness=512/1024/2048, mc_steps=1..20 and explicit opt_steps>0");
    if (!USE_CUDA)
        throw std::invalid_argument("population_search requires a CUDA build");
    spdlog::info("Population search: mode={} initial={} extra_rounds={} evaluations_per_solve={} opt_steps={}",
                 mode, dp.exhaustiveness, dp.mc_steps, dp.population_evaluations, dp.opt_steps);
}

static void set_sampling_box(DockParam& dp, Real x, Real y, Real z,
                             Real sx, Real sy, Real sz, Real inner = 0){
    if (!std::isfinite(inner) || inner < 0)
        throw std::invalid_argument("Settings.inner_box must be finite and nonnegative (0 disables it)");
    if (!std::isfinite(dp.box_prec) || dp.box_prec <= 0)
        throw std::invalid_argument("Advanced.box_prec must be finite and positive");
    // A free torsion spans a full turn. Narrower library ranges use the same precision.
    if (!std::isfinite(dp.tor_prec) || !center_sampling::bin_count(2 * PI, dp.tor_prec))
        throw std::invalid_argument("Advanced.tor_prec must be finite, positive and give a valid bin count");

    dp.use_inner_box = inner > 0;
    const auto axis = [&](const char* name, Real center, Real size,
                          Real& lo, Real& hi, Real& inner_lo, Real& inner_hi){
        if (!std::isfinite(center))
            throw std::invalid_argument(std::string("Settings.center_") + name + " must be finite");
        lo = center - size / 2;
        hi = center + size / 2;
        if (!(lo < hi) || !std::isfinite(hi - lo))
            throw std::invalid_argument(std::string("Settings.size_") + name + " must give a finite positive width");
        if (dp.use_inner_box){
            inner_lo = std::max(center - inner / 2, lo);
            inner_hi = std::min(center + inner / 2, hi);
            if (!(inner_lo < inner_hi))
                throw std::invalid_argument("Settings.inner_box is too small at the specified center");
        }
        const Real span = dp.use_inner_box ? inner_hi - inner_lo : hi - lo;
        if (!center_sampling::bin_count(span, dp.box_prec))
            throw std::invalid_argument("Advanced.box_prec gives too many bins for the sampling box");
    };
    Box& b = dp.box;
    Box& in = dp.inner_box;
    axis("x", x, sx, b.x_lo, b.x_hi, in.x_lo, in.x_hi);
    axis("y", y, sy, b.y_lo, b.y_hi, in.y_lo, in.y_hi);
    axis("z", z, sz, b.z_lo, b.z_hi, in.z_lo, in.z_hi);
}

// Use the same screen policy for YAML and the binding. Task overrides and
// the per-batch opt_steps heuristic are applied later.
static void apply_search_preset(DockParam& dp, const std::string& mode, bool constrained){
    constexpr int factor = USE_CUDA ? 2 : 1;
    if (mode == "fast"){
        dp.exhaustiveness = 64 * factor;
        dp.mc_steps = 20;
    } else if (mode == "balance"){
        dp.exhaustiveness = 128 * factor;
        dp.mc_steps = 30;
    } else if (mode == "detail"){
        dp.exhaustiveness = 256 * factor;
        dp.mc_steps = 40;
    } else if (mode != "free"){
        throw std::invalid_argument("Unsupported search_mode '" + mode +
                                    "' (expected fast, balance, detail or free)");
    }

    if (dp.opt_steps < 0){
        dp.opt_steps = -1;
        spdlog::info("Use heuristic method to decide opt_steps");
    }
    set_constraint_docking(dp, constrained);
    if (constrained) set_randomize(dp, false);
}

// Capture the typed inputs before presets, task overrides and batch sizing.
// The binding already filled its defaults. Only YAML distinguishes omitted keys.
static void log_search_preset(const char* route, const std::string& mode, const DockParam& dp,
                              int chains, int mc, int opt, bool randomize, const YAML::Node* yaml = nullptr){
    const auto requested = [yaml](const char* section, const char* key, auto value){
        if (yaml && (!(*yaml)[section] || !(*yaml)[section][key])) return std::string("unspecified");
        return fmt::format("{}", value);
    };
    spdlog::info("ud2_budget stage=preset route={} version={} build_backend={} mode={} seed={} "
                 "requested_exhaustiveness={} requested_mc_steps={} requested_opt_steps={} "
                 "requested_randomize={} requested_constraint_docking={} "
                 "exhaustiveness={} mc_steps={} opt_steps={} randomize={} constraint_docking={}",
                 route, UD2_ENGINE_VERSION, USE_CUDA ? "cuda" : "cpu", mode, dp.seed,
                 requested("Advanced", "exhaustiveness", chains),
                 requested("Advanced", "mc_steps", mc), requested("Advanced", "opt_steps", opt),
                 requested("Advanced", "randomize", randomize),
                 requested("Settings", "constraint_docking", dp.constraint_docking),
                 dp.exhaustiveness, dp.mc_steps, dp.opt_steps, dp.randomize, dp.constraint_docking);
}

DockParam parse_config(const YAML::Node& config, RunConfig& run){
    check_bias_keys(config);
    if (config["Advanced"]) check_bias_keys(config["Advanced"]);
    int mc_steps = 0;
    DockParam dock_param;
    int ncpu = std::thread::hardware_concurrency();

    // Load ncpu from config (the caller sets the OpenMP threads)
    ncpu = get_config_with_err<int>(config, "Hardware", "ncpu", ncpu);
    dock_param.ncpu = ncpu;

    // -------------------------------  Parse Advanced -------------------------------
    dock_param.exhaustiveness = get_config_with_err<int>(config, "Advanced", "exhaustiveness", dock_param.exhaustiveness);;
    set_randomize(dock_param, get_config_with_err<bool>(config, "Advanced", "randomize", dock_param.randomize));
    dock_param.mc_steps = get_config_with_err<int>(config, "Advanced", "mc_steps", mc_steps);
    dock_param.opt_steps = get_config_with_err<int>(config, "Advanced", "opt_steps", dock_param.opt_steps);
    const int requested_opt_steps = dock_param.opt_steps;

    dock_param.refine_steps = get_config_with_err<int>(config, "Advanced", "refine_steps", dock_param.refine_steps);
    if (config["Advanced"] && config["Advanced"]["refine_top_k"]) {
        set_refine_top_k(dock_param, get_config_with_err<int>(config, "Advanced", "refine_top_k", dock_param.refine_top_k));
    }
    dock_param.use_grid = get_config_with_err<bool>(config, "Advanced", "use_grid", dock_param.use_grid);
    dock_param.grid_spacing = get_config_with_err<Real>(config, "Advanced", "grid_spacing", dock_param.grid_spacing);
    dock_param.grid_margin = get_config_with_err<Real>(config, "Advanced", "grid_margin", dock_param.grid_margin);

    // box
    Real center_x = get_config_with_err<Real>(config, "Settings", "center_x");
    Real center_y = get_config_with_err<Real>(config, "Settings", "center_y");
    Real center_z = get_config_with_err<Real>(config, "Settings", "center_z");
    Real size_x = get_config_with_err<Real>(config, "Settings", "size_x");
    Real size_y = get_config_with_err<Real>(config, "Settings", "size_y");
    Real size_z = get_config_with_err<Real>(config, "Settings", "size_z");
    dock_param.tor_prec = get_config_with_err<Real>(config, "Advanced", "tor_prec", dock_param.tor_prec);
    dock_param.box_prec = get_config_with_err<Real>(config, "Advanced", "box_prec", dock_param.box_prec);
    // Settings.inner_box: edge length (A) of an inner box around the box center that the ligand
    // heavy-atom centroid must stay in; 0 = off (10 A is the benchmark protocol).
    Real inner_box_size = get_config_with_err<Real>(config, "Settings", "inner_box", Real(0));
    set_sampling_box(dock_param, center_x, center_y, center_z, size_x, size_y, size_z, inner_box_size);
    if (dock_param.use_inner_box){
        spdlog::info("Inner box: ligand heavy-atom centroid kept within {:.1f} A of the box center", inner_box_size / 2);
    }

    run.task = get_config_with_err<std::string>(config, "Settings", "task", "screen");

    // Input
    run.ligand_dms_full = get_config_with_err<std::string>(config, "Inputs", "ligand_dms_full", std::string(""));
    run.receptor_dms_full = get_config_with_err<std::string>(config, "Inputs", "receptor_dms_full", std::string(""));

    if (config["Inputs"]["selected_poses"])
        dock_param.selected_poses = config["Inputs"]["selected_poses"].as<std::string>();

    bool use_tor_lib = get_config_with_err<bool>(config, "Advanced", "tor_lib", true);
    if (not use_tor_lib){
        spdlog::warn("Torsion Library is NOT used.");
    }
    set_tor_lib(dock_param, use_tor_lib);
    if (run.ligand_dms_full.empty() || run.receptor_dms_full.empty()) {
        spdlog::critical("No input specified: need Inputs.ligand_dms_full + Inputs.receptor_dms_full");
        exit(1);
    }
    // DMS paths for DockTask to load FF params during run() (single-ligand uses these; multi-ligand has
    // pre-loaded ff_data_list); Advanced.ligand_dms / protein_dms below override them when given
    dock_param.ligand_dms_path = run.ligand_dms_full;
    dock_param.protein_dms_path = run.receptor_dms_full;

#if USE_CUDA
    run.gpu_device_id = get_config_with_err<int>(config, "Hardware", "gpu_device_id", 0);
#endif

    // Advanced
    dock_param.num_pose = get_config_with_err<int>(config, "Advanced", "num_pose", dock_param.num_pose);
    dock_param.rescore_pool = get_config_with_err<int>(config, "Advanced", "rescore_pool", dock_param.rescore_pool);
    dock_param.rmsd_limit = get_config_with_err<Real>(config, "Advanced", "rmsd_limit", dock_param.rmsd_limit);
    dock_param.energy_range = get_config_with_err<Real>(config, "Advanced", "energy_range", dock_param.energy_range);
    dock_param.seed = get_config_with_err<int>(config, "Advanced", "seed", dock_param.seed);
    // read only when present: an absent key would add a "doesn't exist" warning to every default run
    if (config["Advanced"] && config["Advanced"]["rng_period"]) {
        dock_param.rng_period = get_config_with_err<int>(config, "Advanced", "rng_period", dock_param.rng_period);
    }
    if (dock_param.rng_period < 0){
        spdlog::critical("Advanced.rng_period must be >= 0 (0 = off), got {}", dock_param.rng_period);
        exit(1);
    }
    if (dock_param.rng_period > 0){
        spdlog::info("rng_period = {}: input ligand k draws the MC random streams of ligand k mod {}",
                     dock_param.rng_period, dock_param.rng_period);
    }

    // The top-level bias block supports no, pos, align, receptor_hbond, receptor_cation_pi and receptor_pi_pi. The ring block is for align.
    // Advanced.bias / Advanced.bias_k are
    // read as aliases for one release (the same reads as before, so a run without them logs what it logged); the
    // block wins when both are given.
    std::string bias = get_config_with_err<std::string>(config, "Advanced", "bias", "no");
    Real bias_k = get_config_with_err<Real>(config, "Advanced", "bias_k", dock_param.bias_k);
    const bool bias_alias_given = config["Advanced"] && (config["Advanced"]["bias"] || config["Advanced"]["bias_k"]);
    const auto guidance = config["bias"];
    if (guidance && guidance.IsMap() && guidance["terms"]) {
        if (bias_alias_given) throw std::invalid_argument("bias.terms conflicts with legacy bias options");
        read_combined_bias(guidance, dock_param);
    } else {
        if (bias_alias_given){
            spdlog::warn("Advanced.bias / Advanced.bias_k are deprecated and read for one more release: "
                         "use the top-level block `bias: {{type: {}, k: {}}}`", bias, bias_k);
        }
        if (config["bias"]){
            if (!config["bias"].IsMap()){
                spdlog::critical("The bias block must be a map with type no, pos, align, receptor_hbond, receptor_cation_pi or receptor_pi_pi");
                exit(1);
            }
            if (bias_alias_given){
                spdlog::warn("Both the bias block and Advanced.bias / Advanced.bias_k are given; the bias block wins");
            }
            if (config["bias"]["type"]) bias = get_config_with_err<std::string>(config, "bias", "type", bias);
            if (config["bias"]["k"]) bias_k = get_config_with_err<Real>(config, "bias", "k", bias_k);
            if (config["bias"]["ring"]) read_ring_bias_params(config["bias"]["ring"], dock_param.ring_bias);
            dock_param.bias_stages = read_bias_stages(config["bias"]);
        }
        set_bias(dock_param, bias_type_from_name(bias), bias_k);
        const auto block = config["bias"];
        if (block && block["min_contacts"])
            throw std::invalid_argument("bias.min_contacts is a postselection option only");
        if (block && (block["aromatic"] || block["geometry"]))
            throw std::invalid_argument("Aromatic selectors and geometry belong in receptor_pi_pi bias.sites");
        if (dock_param.bias_type == BT_RECEPTOR_PI_PI) {
            read_pi_pi_bias(block, dock_param, dock_param.bias_k, dock_param.bias_stages.refinement_bias_k.value_or(0));
        } else if (dock_param.bias_type == BT_RECEPTOR_CATION_PI) {
            read_cation_pi_bias(block, dock_param, dock_param.bias_k, dock_param.bias_stages.refinement_bias_k.value_or(0));
        } else if (block && block["cation"]) {
            throw std::invalid_argument("Cations require receptor_cation_pi bias.sites");
        } else if (dock_param.bias_type == BT_RECEPTOR_HBOND) {
            read_hbond_bias(block,dock_param);
        } else if (block && (block["donor"] || block["acceptor"] || block["sites"] || block["aggregation"])) {
            throw std::invalid_argument("Receptor site options require type receptor_hbond, receptor_cation_pi or receptor_pi_pi");
        }
    }

    // Per-ligand atom indices for clustering RMSD (optional)
    if (config["Advanced"] && config["Advanced"]["cluster_atom_indices"]) {
        const auto& node = config["Advanced"]["cluster_atom_indices"];
        if (!node.IsNull() && !node.IsSequence())
            throw std::invalid_argument("Advanced.cluster_atom_indices must be a sequence of rows");
        if (node.IsSequence()) {
            for (size_t i = 0; i < node.size(); i++) {
                std::vector<int> inds;
                if (!node[i].IsNull() && !node[i].IsSequence())
                    throw std::invalid_argument("cluster_atom_indices for ligand " + std::to_string(i) +
                                                " must be a sequence or null");
                if (node[i].IsSequence()) {
                    for (size_t j = 0; j < node[i].size(); j++) {
                        inds.push_back(node[i][j].as<int>());
                    }
                }
                // null / empty YAML entry => empty vector => heavy-atom default
                dock_param.cluster_atom_indices_per_flex.push_back(std::move(inds));
            }
            spdlog::info("Parsed cluster_atom_indices for {} ligands",
                         dock_param.cluster_atom_indices_per_flex.size());
        }
    }

    // -------------------------------  Parse Settings -------------------------------
    std::string search_mode = get_config_with_err<std::string>(config, "Settings", "search_mode", "balance");
    const int requested_chains = dock_param.exhaustiveness;
    const int requested_mc_steps = dock_param.mc_steps;
    const bool requested_randomize = dock_param.randomize;
    const bool constrained = get_config_with_err<bool>(config, "Settings", "constraint_docking", false);
    apply_search_preset(dock_param, search_mode, constrained);

    if (dock_param.exhaustiveness < ncpu) {
        spdlog::warn("Low exhaustiveness doesn't utilize all CPUs");
    }

    dock_param.decomp = get_config_with_err<bool>(config, "Settings", "decomp", false);
    dock_param.angular_hbond = get_config_with_err<bool>(config, "Settings", "angular_hbond", true);

    if (config["Settings"] && config["Settings"]["score_weights"]) {
        read_weights(config["Settings"]["score_weights"], dock_param.weights);
    }
    if (config["Settings"] && config["Settings"]["rescore_weights"]) {
        read_weights(config["Settings"]["rescore_weights"], dock_param.rescore_weights);
    }
    if (config["Settings"] && config["Settings"]["affinity_weights"]) {
        read_weights(config["Settings"]["affinity_weights"], dock_param.affinity_weights);
    }
    log_weights("Score weights", dock_param.weights);
    log_weights("Rescore weights", dock_param.rescore_weights);
    log_weights("Affinity weights", dock_param.affinity_weights);
    // the resolved bias block, logged at start like the weight sets
    log_bias(dock_param);

    // FF minimization (optional) and FF scoring (when DMS paths provided)
    dock_param.ff_minimize_steps = get_config_with_err<int>(config, "Advanced", "ff_minimize_steps", 0);
    int ff_mode_int = get_config_with_err<int>(config, "Advanced", "ff_minimize_mode", 0);
    if (ff_mode_int < 0 || ff_mode_int > 1) {
        spdlog::error("ff_minimize_mode must be 0 (internal) or 1 (cartesian)");
        exit(1);
    }
    dock_param.ff_minimize_mode = static_cast<FFMinimizeMode>(ff_mode_int);
    if (dock_param.ff_minimize_mode == FFMIN_CARTESIAN && dock_param.ff_minimize_steps <= 0) {
        spdlog::error("ff_minimize_mode=cartesian requires ff_minimize_steps > 0");
        exit(1);
    }
    // FF parameter source. Single-ligand input: Advanced.ligand_dms / protein_dms when given, else
    // the Inputs DMS files; DockTask::run reads them and logs the source when the FF loads.
    // Merged multi-ligand input: the per-ligand FF was read from the Inputs files (main.cpp logs the source).
    const std::string adv_ligand_dms = get_config_with_err<std::string>(config, "Advanced", "ligand_dms", std::string(""));
    const std::string adv_protein_dms = get_config_with_err<std::string>(config, "Advanced", "protein_dms", std::string(""));
    if (!adv_ligand_dms.empty()) dock_param.ligand_dms_path = adv_ligand_dms;
    if (!adv_protein_dms.empty()) dock_param.protein_dms_path = adv_protein_dms;
    if (!dock_param.ligand_dms_path.empty() && !dock_param.protein_dms_path.empty()) {
        if (dock_param.ff_minimize_steps > 0) {
            spdlog::info("FF minimization enabled: {} steps", dock_param.ff_minimize_steps);
        }
    } else if (dock_param.ff_minimize_steps > 0) {
        spdlog::warn("FF minimization requires both ligand_dms and protein_dms paths; disabling.");
        dock_param.ff_minimize_steps = 0;
    }

    // Output
    run.output_dir = get_config_with_err<std::string>(config, "Outputs", "dir");

    parse_population(config, run.task, search_mode, dock_param);
    log_search_preset("cli", search_mode, dock_param, requested_chains, requested_mc_steps,
                      requested_opt_steps, requested_randomize, &config);
    return dock_param;
}


// ===================== the arguments of the Python pipeline =====================

DockParam param_from_args(const PipelineArgs& args){
    DockParam dock_param;

    set_sampling_box(dock_param, args.center_x, args.center_y, args.center_z,
                     args.size_x, args.size_y, args.size_z);

    // Set DMS paths for DockTask
    dock_param.ligand_dms_path = args.ligand_dms_path;
    dock_param.protein_dms_path = args.receptor_dms_path;

    // Set docking parameters
    dock_param.exhaustiveness = args.exhaustiveness;
    set_randomize(dock_param, args.randomize);
    dock_param.mc_steps = args.mc_steps;
    dock_param.opt_steps = args.opt_steps;
    dock_param.refine_steps = args.refine_steps;
    set_refine_top_k(dock_param, args.refine_top_k);
    dock_param.num_pose = args.num_pose;
    dock_param.rescore_pool = args.rescore_pool;
    dock_param.rmsd_limit = args.rmsd_limit;
    dock_param.energy_range = args.energy_range;
    dock_param.seed = args.seed;
    dock_param.ff_minimize_steps = args.ff_minimize_steps;
    if (args.ff_minimize_mode < 0 || args.ff_minimize_mode > 1) {
        throw std::invalid_argument("ff_minimize_mode must be 0 (internal) or 1 (cartesian)");
    }
    dock_param.ff_minimize_mode = static_cast<FFMinimizeMode>(args.ff_minimize_mode);
    if (dock_param.ff_minimize_mode == FFMIN_CARTESIAN && dock_param.ff_minimize_steps <= 0) {
        throw std::invalid_argument("ff_minimize_mode=cartesian requires ff_minimize_steps > 0");
    }
    dock_param.decomp = args.decomp;
    set_tor_lib(dock_param, args.use_tor_lib);

    // Bias
    if (args.bias == "receptor_pi_pi")
        throw std::invalid_argument("receptor_pi_pi requires the ud2 CLI and bias.sites");
    if (args.bias == "receptor_cation_pi")
        throw std::invalid_argument("receptor_cation_pi requires the ud2 CLI and bias.sites");
    if (args.bias == "receptor_hbond")
        throw std::invalid_argument("receptor_hbond requires the ud2 CLI and bias.donor, bias.acceptor or bias.sites");
    set_bias(dock_param, bias_type_from_name(args.bias), args.bias_k);

    apply_search_preset(dock_param, args.search_mode, args.constraint_docking);

    if (dock_param.exhaustiveness < std::thread::hardware_concurrency()) {
        spdlog::warn("Low exhaustiveness doesn't utilize all CPUs");
    }

    dock_param.cluster_atom_indices_per_flex = args.cluster_atom_indices;
    dock_param.constrained_atom_indices_per_flex = args.constrained_atom_indices;

    log_bias(dock_param);
    log_search_preset("pybind", args.search_mode, dock_param, args.exhaustiveness, args.mc_steps,
                      args.opt_steps, args.randomize);
    return dock_param;
}
