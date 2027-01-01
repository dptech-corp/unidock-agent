//
// DMS reader implementation using SQLite3 amalgamation.
//

#include "dms_reader.h"
#include "score/vina.h"
#include <sqlite3.h>
#include <spdlog/spdlog.h>
#include <array>
#include <charconv>
#include <cmath>
#include <iterator>
#include <map>
#include <limits>
#include <stdexcept>
#include <set>
#include <numeric>
#include <sstream>
#include <algorithm>
#include <unordered_map>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

/// RAII wrapper for sqlite3 database handle.
struct SqliteDB {
    sqlite3* db = nullptr;

    SqliteDB(const std::string& path) {
        int rc = sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr);
        if (rc != SQLITE_OK) {
            std::string err = sqlite3_errmsg(db);
            sqlite3_close(db);
            db = nullptr;
            throw std::runtime_error("Failed to open DMS file: " + path + " (" + err + ")");
        }
    }

    ~SqliteDB() {
        if (db) sqlite3_close(db);
    }

    // Non-copyable
    SqliteDB(const SqliteDB&) = delete;
    SqliteDB& operator=(const SqliteDB&) = delete;
};

/// RAII wrapper for sqlite3 prepared statement.
struct SqliteStmt {
    sqlite3_stmt* stmt = nullptr;

    SqliteStmt(sqlite3* db, const std::string& sql) {
        int rc = sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
        if (rc != SQLITE_OK) {
            throw std::runtime_error(
                "SQL prepare failed: " + sql + " (" + sqlite3_errmsg(db) + ")");
        }
    }

    ~SqliteStmt() {
        if (stmt) sqlite3_finalize(stmt);
    }

    bool step() {
        const int rc = sqlite3_step(stmt);
        if (rc == SQLITE_ROW) return true;
        if (rc == SQLITE_DONE) return false;
        throw std::runtime_error(sqlite3_errmsg(sqlite3_db_handle(stmt)));
    }

    int col_int(int i)    { return sqlite3_column_int(stmt, i); }
    double col_dbl(int i) { return sqlite3_column_double(stmt, i); }
    const char* col_str(int i) {
        const unsigned char* s = sqlite3_column_text(stmt, i);
        return s ? reinterpret_cast<const char*>(s) : "";
    }

    // Non-copyable
    SqliteStmt(const SqliteStmt&) = delete;
    SqliteStmt& operator=(const SqliteStmt&) = delete;
};

/// " WHERE col >= off AND col < off + natom", so a per-ligand read of a MERGED multi-ligand
/// DMS touches only its own rows. Without it each of these queries scans the whole table once
/// per ligand, which is quadratic in the ligand count: on a 7316-ligand screening file the
/// loader spent 324 s of a 1740 s run. Integers only, formatted in, so no binding is needed.
static std::string range_clause(const char* col, int off, int natom){
    return std::string(" WHERE ") + col + " >= " + std::to_string(off)
         + " AND " + col + " < " + std::to_string(off + natom);
}

bool finite_fields(SqliteStmt& q, int first) {
    for (int i = first; i < sqlite3_column_count(q.stmt); ++i) {
        const int type = sqlite3_column_type(q.stmt, i);
        if ((type != SQLITE_INTEGER && type != SQLITE_FLOAT) ||
            !std::isfinite(static_cast<Real>(q.col_dbl(i))))
            return false;
    }
    return true;
}

/// Read per-atom FF parameters (charge, LJ sigma/epsilon, anum, coords).
void read_atom_params(sqlite3* db, FFAtomParams& out, const TableScope& scope = {}) {
    // Join particle with nonbonded_param via nbtype
    SqliteStmt q(db,
        "SELECT p.id, p.anum, p.charge, p.x, p.y, p.z, np.sigma, np.epsilon "
        "FROM particle p "
        "JOIN nonbonded_param np ON p.nbtype = np.id" +
        (scope.merged ? range_clause("p.id", scope.off, scope.natom) : "") + " ORDER BY p.id");

    while (q.step()) {
        if (!finite_fields(q, 2) || q.col_dbl(6) < 0 || q.col_dbl(7) < 0) continue;
        out.anum.push_back(q.col_int(1));
        out.charge.push_back(static_cast<Real>(q.col_dbl(2)));
        out.x.push_back(static_cast<Real>(q.col_dbl(3)));
        out.y.push_back(static_cast<Real>(q.col_dbl(4)));
        out.z.push_back(static_cast<Real>(q.col_dbl(5)));
        out.sigma.push_back(static_cast<Real>(q.col_dbl(6)));
        out.epsilon.push_back(static_cast<Real>(q.col_dbl(7)));
    }
    out.natom = static_cast<int>(out.anum.size());
}

/// Number of rows in the particle table.
int count_particles(sqlite3* db) {
    SqliteStmt q(db, "SELECT COUNT(*) FROM particle");
    return q.step() ? q.col_int(0) : 0;
}

// Check storage class and range before SQLite can coerce NULL, text or a large
// integer to a valid-looking 32-bit atom index.
int read_index(SqliteStmt& q, int col, const char* field) {
    if (sqlite3_column_type(q.stmt, col) != SQLITE_INTEGER)
        throw std::runtime_error(fmt::format("Expected an integer in {}", field));
    const auto index = sqlite3_column_int64(q.stmt, col);
    if (index < 0 || index > std::numeric_limits<int>::max())
        throw std::runtime_error(fmt::format("Invalid {} {}", field, index));
    return static_cast<int>(index);
}

enum class AtomSource { receptor, ligand, merged };

// Match the default Vina element rules used by the DMS writers. Met_D also
// covers elements with no specific type. The receptor writer falls back to it
// for B and At, which have dedicated types in the ligand writer.
bool matches_element(int type, int anum, AtomSource source) {
    static constexpr int elements[] = {
        1, 5, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 14, 15, 16, 17, 35, 53, 85
    };
    static_assert(std::size(elements) == VN_TYPE_Met_D);
    if (type != VN_TYPE_Met_D) return elements[type] == anum;
    if (source == AtomSource::receptor && (anum == 5 || anum == 85)) return true;
    return std::find(std::begin(elements), std::end(elements), anum) == std::end(elements);
}

// Merge two ordered cursors in a single pass. An inner join would hide orphans
// and missing assignments. Validate every atom before any box or H filtering.
template<class Consume>
void read_typed_atoms(sqlite3* db, const AtomTypeProps& types, AtomSource source, Consume consume) {
    SqliteStmt p(db, source == AtomSource::receptor ?
        "SELECT id, x, y, z, charge, anum, resname, resid, chain, name FROM particle ORDER BY id" :
        "SELECT id, x, y, z, charge, anum FROM particle ORDER BY id");
    SqliteStmt a(db, source == AtomSource::merged ?
        "SELECT atom_id, vina_type, molecule_id FROM ud2_atom_props ORDER BY atom_id" :
        "SELECT atom_id, vina_type FROM ud2_atom_props ORDER BY atom_id");
    int previous = -1;
    while (p.step()) {
        const int id = read_index(p, 0, "particle.id");
        if (id == previous)
            throw std::runtime_error(fmt::format("Duplicate particle.id {}", id));
        if (!a.step())
            throw std::runtime_error(fmt::format("Missing ud2_atom_props for atom {}", id));
        const int key = read_index(a, 0, "ud2_atom_props.atom_id");
        if (key < id)
            throw std::runtime_error(fmt::format("Duplicate or orphan ud2_atom_props for atom {}", key));
        if (key > id)
            throw std::runtime_error(fmt::format("Missing ud2_atom_props for atom {}", id));
        if (sqlite3_column_type(a.stmt, 1) != SQLITE_INTEGER ||
            sqlite3_column_type(p.stmt, 5) != SQLITE_INTEGER)
            throw std::runtime_error(fmt::format(
                "Expected integer ud2_atom_props.vina_type and particle.anum for atom {}", id));
        const auto type = sqlite3_column_int64(a.stmt, 1);
        const auto anum = sqlite3_column_int64(p.stmt, 5);
        if (type < 0 || type >= types.num_types || type > VN_TYPE_Met_D ||
            anum < 1 || anum > 118 || !matches_element(type, anum, source))
            throw std::runtime_error(fmt::format(
                "Invalid ud2_atom_props for atom {}: vina_type {} with atomic number {}", id, type, anum));
        const int mol_id = source == AtomSource::merged ? read_index(a, 2, "ud2_atom_props.molecule_id") : 0;
        consume(p, id, static_cast<int>(type), mol_id);
        previous = id;
    }
    if (a.step())
        throw std::runtime_error(fmt::format("Duplicate or orphan ud2_atom_props for atom {}",
                                             read_index(a, 0, "ud2_atom_props.atom_id")));
    if (previous < 0) throw std::runtime_error("Cannot read ud2_atom_props for an empty particle table");
}

} // anonymous namespace

/// Check whether a SQLite table exists in the database.
static bool table_exists(sqlite3* db, const char* table_name) {
    std::string sql = "SELECT name FROM sqlite_master WHERE type='table' AND name='";
    sql += table_name;
    sql += "'";
    SqliteStmt q(db, sql);
    return q.step();
}

// The mapped core may be smaller than the rigid root (e.g. unmapped hydrogens).
// Store local indices on the ligand before the engine groups it by size.
static void read_template_core(sqlite3* db, const TableScope& scope, UDFlexMol& mol) {
    std::string sql = "SELECT atom_id FROM ud2_template_core";
    if (scope.merged) sql += range_clause("atom_id", scope.off, scope.natom);
    SqliteStmt q(db, sql + " ORDER BY atom_id");
    while (q.step()) {
        const int atom = q.col_int(0) - scope.off;
        if (atom < 0 || atom >= mol.natom)
            throw std::runtime_error("Template core atom outside ligand atom range");
        mol.template_core_atoms.push_back(atom);
    }
}


// ===================== Extension table registry =====================

static std::vector<TableReaderEntry>& table_registry() {
    static std::vector<TableReaderEntry> registry{{"ud2_template_core", read_template_core, ""}};
    return registry;
}

void register_table_reader(const char* table, TableReader fn) {
    TableReaderEntry entry;
    entry.table = table;
    entry.read = fn;
    table_registry().push_back(entry);
}

void register_table_reader(const TableReaderEntry& entry) {
    table_registry().push_back(entry);
}

const std::vector<TableReaderEntry>& registered_table_readers() {
    return table_registry();
}

bool dms_has_table(sqlite3* db, const char* table) {
    return table_exists(db, table);
}

/// The entry's table, or its companion, is in the file.
static bool entry_present(sqlite3* db, const TableReaderEntry& entry) {
    return table_exists(db, entry.table.c_str())
        || (!entry.companion.empty() && table_exists(db, entry.companion.c_str()));
}

/// The registered extension tables of one ligand, each when the table (or its companion) exists.
static void read_registered_tables(sqlite3* db, const TableScope& scope, UDFlexMol& out) {
    for (const auto& entry : table_registry()) {
        if (entry_present(db, entry)) entry.read(db, scope, out);
    }
}

/// The whole-file checks of a merged read: before the first ligand (ligands nullptr) or after the last.
static void check_registered_tables(sqlite3* db, bool before, const UDFlexMol* ligands, size_t n) {
    for (const auto& entry : table_registry()) {
        const MergedTableCheck check = before ? entry.before_merged : entry.after_merged;
        if (check != nullptr && entry_present(db, entry)) check(db, ligands, n);
    }
}

namespace {

// A LEFT JOIN keeps terms with missing parameter references visible. Reject malformed
// fields here, before SQLite converts NULL to zero or an index reaches the pair lookup.
bool valid_ff_row(SqliteStmt& q, int atom_count, const TableScope& scope) {
    for (int i = 0; i < atom_count; ++i) {
        const auto id = sqlite3_column_int64(q.stmt, i);
        if (sqlite3_column_type(q.stmt, i) != SQLITE_INTEGER ||
            id < scope.off || id >= scope.off + scope.natom)
            return false;
        for (int j = 0; j < i; ++j)
            if (id == q.col_int(j)) return false;
    }
    return finite_fields(q, atom_count);
}

// Match the GAFF2 terms to the actual covalent graph, independently of their row order.
// 1-4 pairs are determined by shortest path, including in rings. Internal-coordinate
// DMS inputs may omit the harmonic tables altogether.
std::string check_ligand_topology(sqlite3* db, const TableScope& scope, const FFMinData& ff) {
    using Pair = std::pair<int, int>;
    auto pair = [](int i, int j) { return Pair{std::min(i, j), std::max(i, j)}; };
    std::vector<std::vector<int>> neighbors(scope.natom);
    std::set<Pair> bonds;
    if (!table_exists(db, "bond")) return "missing bond table";
    SqliteStmt q(db, "SELECT p0, p1 FROM bond" +
                     (scope.merged ? range_clause("p0", scope.off, scope.natom) : ""));
    while (q.step()) {
        if (!valid_ff_row(q, 2, scope)) return "invalid bond atom indices";
        const int i = q.col_int(0) - scope.off, j = q.col_int(1) - scope.off;
        if (!bonds.insert(pair(i, j)).second) return "duplicate bond";
        neighbors[i].push_back(j);
        neighbors[j].push_back(i);
    }

    const bool harmonic = !ff.lig_bonds.empty() || !ff.lig_angles.empty();
    std::set<Pair> stretches, excluded, pairs14;
    std::set<std::array<int, 3>> bends;
    for (const auto& b : ff.lig_bonds) {
        if (b.r0 <= 0 || b.fc <= 0 || !stretches.insert(pair(b.i, b.j)).second)
            return "invalid or duplicate stretch_harm term";
    }
    if (harmonic && stretches != bonds) return "stretch_harm terms do not match bonds";
    for (const auto& a : ff.lig_angles) {
        // LEaP writes 3.141594 radians for a linear angle. GAFF2 also has
        // explicit zero-strength bends, distinct from a missing parameter.
        if (a.theta0 <= 0 || a.theta0 > Real(M_PI + 1e-5) || a.fc < 0 ||
            !bends.insert({std::min(a.i, a.k), a.j, std::max(a.i, a.k)}).second)
            return "invalid or duplicate angle_harm term";
    }
    for (const auto& e : ff.lig_exclusions) excluded.insert(pair(e.i, e.j));
    for (const auto& p : ff.lig_pairs_14)
        if (!pairs14.insert(pair(p.i, p.j)).second) return "duplicate 1-4 pair";

    std::set<Pair> close = bonds;
    for (int j = 0; j < scope.natom; ++j) {
        for (int i : neighbors[j]) {
            for (int k : neighbors[j]) {
                if (i >= k) continue;
                close.emplace(i, k);
                if (harmonic && !bends.erase({i, j, k}))
                    return fmt::format("missing angle_harm term for atoms {}, {}, {}", i, j, k);
            }
        }
    }
    if (!bends.empty()) return "angle_harm term outside bond graph";
    for (const auto& p : close)
        if (!excluded.count(p) || pairs14.count(p)) return "missing or overridden 1-2/1-3 exclusion";

    // A proper torsion follows a three-bond path in either orientation. Improper
    // torsions are force-field specific and cannot be inferred from connectivity.
    std::set<std::array<int, 4>> torsions;
    for (const auto& t : ff.lig_torsions) {
        torsions.insert({t.p0, t.p1, t.p2, t.p3});
        torsions.insert({t.p3, t.p2, t.p1, t.p0});
    }
    for (const auto& [j, k] : bonds) {
        for (int i : neighbors[j]) {
            for (int l : neighbors[k]) {
                if (i == k || j == l || i == l) continue;
                if (!close.count(pair(i, l)) && !pairs14.count(pair(i, l)))
                    return fmt::format("missing 1-4 pair for atoms {}, {}", i, l);
                if (!torsions.count({i, j, k, l}))
                    return fmt::format("missing proper torsion for atoms {}, {}, {}, {}", i, j, k, l);
            }
        }
    }
    return {};
}

// Use exactly the same joins, rebasing and validation for a single ligand and
// for each member of a merged DMS. The first atom identifies the owner of a
// term, so a reference into the next molecule is rejected rather than filtered out.
std::string read_ligand_terms(sqlite3* db, const TableScope& scope, FFMinData& ff) {
    const int off = scope.off;
    const std::string where = scope.merged ? range_clause("t.p0", off, scope.natom) : "";
    auto read_terms = [&](const std::string& table, const char* fields, int natoms, auto add) {
        if (!table_exists(db, (table + "_term").c_str())) return true;
        if (!table_exists(db, (table + "_param").c_str())) return false;
        SqliteStmt q(db, std::string("SELECT ") + fields + " FROM " + table + "_term t LEFT JOIN " +
                         table + "_param p ON t.param = p.id" + where);
        while (q.step()) {
            if (!valid_ff_row(q, natoms, scope)) return false;
            add(q);
        }
        return true;
    };
    if (!read_terms("pair_12_6_es", "t.p0, t.p1, p.aij, p.bij, p.qij", 2, [&](SqliteStmt& q) {
            ff.lig_pairs_14.push_back({q.col_int(0) - off, q.col_int(1) - off,
                                       Real(q.col_dbl(2)), Real(q.col_dbl(3)), Real(q.col_dbl(4))});
        })) return "invalid pair_12_6_es term or parameter";

    if (!read_terms("dihedral_trig", "t.p0, t.p1, t.p2, t.p3, p.phi0, p.fc0, p.fc1, p.fc2, p.fc3, p.fc4, p.fc5, p.fc6",
                    4, [&](SqliteStmt& q) {
            FFTorsion t{};
            t.p0 = q.col_int(0) - off;
            t.p1 = q.col_int(1) - off;
            t.p2 = q.col_int(2) - off;
            t.p3 = q.col_int(3) - off;
            t.phi0 = Real(q.col_dbl(4) * M_PI / 180.0);
            for (int k = 0; k < 7; ++k) t.fc[k] = Real(q.col_dbl(5 + k));
            ff.lig_torsions.push_back(t);
        })) return "invalid dihedral_trig term or parameter";

    if (table_exists(db, "exclusion")) {
        SqliteStmt q(db, "SELECT t.p0, t.p1 FROM exclusion t" + where);
        while (q.step()) {
            if (!valid_ff_row(q, 2, scope)) return "invalid exclusion atom indices";
            ff.lig_exclusions.push_back({q.col_int(0) - off, q.col_int(1) - off});
        }
    }
    if (!read_terms("stretch_harm", "t.p0, t.p1, p.r0, p.fc", 2, [&](SqliteStmt& q) {
            ff.lig_bonds.push_back({q.col_int(0) - off, q.col_int(1) - off,
                                    Real(q.col_dbl(2)), Real(q.col_dbl(3))});
        })) return "invalid stretch_harm term or parameter";
    if (!read_terms("angle_harm", "t.p0, t.p1, t.p2, p.theta0, p.fc", 3, [&](SqliteStmt& q) {
            ff.lig_angles.push_back({q.col_int(0) - off, q.col_int(1) - off, q.col_int(2) - off,
                                     Real(q.col_dbl(3) * M_PI / 180.0), Real(q.col_dbl(4))});
        })) return "invalid angle_harm term or parameter";

    const auto error = check_ligand_topology(db, scope, ff);
    if (!error.empty()) return error;
    ff.build_pair_lookup();
    ff.loaded = true;
    return {};
}

} // anonymous namespace

void read_ligand_dms(const std::string& dms_path, FFMinData& out, bool warn_unpopulated) {
    spdlog::info("Reading ligand DMS: {}", dms_path);
    SqliteDB db(dms_path);
    // No FF: loaded = false and no ligand FF data, whatever `out` held before
    auto drop_ligand_ff = [&out]() {
        out.lig_atoms = FFAtomParams();
        out.lig_pairs_14.clear();
        out.lig_torsions.clear();
        out.lig_exclusions.clear();
        out.lig_bonds.clear();
        out.lig_angles.clear();
        out.pair_type.clear();
        out.loaded = false;
    };

    drop_ligand_ff();

    // If core FF tables are absent (no antechamber/GAFF2 parameterization),
    // skip all FF loading.
    if (!table_exists(db.db, "nonbonded_param")) {
        spdlog::info("  No FF tables (nonbonded_param absent); FF scoring disabled for this ligand");
        return;
    }

    // 1. Per-atom params. The FF arrays are index-aligned with the flex atoms, so every particle
    // needs nonbonded parameters. An empty table is a deliberately Vina-only DMS (info, like an
    // absent one); a partial table is a broken parameterisation (warning).
    read_atom_params(db.db, out.lig_atoms);
    const int n_particle = count_particles(db.db);
    if (out.lig_atoms.natom == 0) {
        spdlog::info("  No FF parameters (nonbonded_param empty); FF scoring disabled for this ligand");
        drop_ligand_ff();
        return;
    }
    if (out.lig_atoms.natom != n_particle) {
        const std::string msg = fmt::format("  Ligand DMS {}: nonbonded parameters for {} of {} atoms; "
                                            "FF scoring disabled for this ligand",
                                            dms_path, out.lig_atoms.natom, n_particle);
        if (warn_unpopulated) spdlog::warn(msg);
        else spdlog::info(msg);
        drop_ligand_ff();
        return;
    }
    spdlog::info("  Ligand atoms: {}", out.lig_atoms.natom);

    const auto error = read_ligand_terms(db.db, {0, n_particle, false}, out);
    if (!error.empty()) {
        const auto msg = fmt::format("  Ligand DMS {}: {}; FF scoring disabled for this ligand", dms_path, error);
        if (warn_unpopulated) spdlog::warn(msg);
        else spdlog::info(msg);
        drop_ligand_ff();
        return;
    }
    spdlog::info("  Ligand: {} 1-4 pairs, {} torsions, {} exclusions, {} bonds, {} angles",
                 out.lig_pairs_14.size(), out.lig_torsions.size(), out.lig_exclusions.size(),
                 out.lig_bonds.size(), out.lig_angles.size());
    spdlog::info("Ligand DMS loaded successfully.");
}


void read_receptor_dms(const std::string& dms_path, FFMinData& out) {
    spdlog::info("Reading receptor DMS: {}", dms_path);
    SqliteDB db(dms_path);

    // A Vina-only receptor must never leave a previously loaded ligand enabled
    // for a ligand-only minimization.
    out.rec_atoms = FFAtomParams();
    if (!table_exists(db.db, "nonbonded_param")) {
        const char* msg = "  Receptor nonbonded_param absent; FF scoring disabled";
        if (out.loaded) spdlog::warn(msg);
        else spdlog::info(msg);
        out.loaded = false;
        return;
    }

    // Per-atom params only (receptor is rigid, no bonded terms needed). Every particle needs
    // nonbonded parameters, as for the ligand; FF scoring needs both sides, so an empty or
    // partial table switches a ligand FF loaded before off.
    read_atom_params(db.db, out.rec_atoms);
    const int n_particle = count_particles(db.db);
    if (out.rec_atoms.natom == 0 || out.rec_atoms.natom != n_particle) {
        const std::string msg = fmt::format("  Receptor DMS {}: nonbonded parameters for {} of {} atoms; "
                                            "FF scoring disabled", dms_path, out.rec_atoms.natom, n_particle);
        // Warn only when a ligand FF was waiting for it
        if (out.loaded) spdlog::warn(msg);
        else spdlog::info(msg);
        out.rec_atoms = FFAtomParams();
        out.loaded = false;
        return;
    }
    spdlog::info("  Receptor atoms: {}", out.rec_atoms.natom);
    spdlog::info("Receptor DMS loaded successfully.");
}


// ===================== Enriched DMS readers (replace JSON) =====================

// Helpers for torsion-based fragment splitting (used to exclude intra pairs)

bool checkInAnySameSet(const std::vector<std::set<int>>& frags, int v1, int v2) {
    for (const auto& frag: frags) {
        if (frag.find(v1) != frag.end() && frag.find(v2) != frag.end()) {
            return true;
        }
    }
    return false;
}


/**
 * @brief Vina excludes intramolecular pairs separated by up to three bonds (1-2, 1-3, 1-4).
 * DMS files from a force-field preparation carry them in the exclusion / pair_12_6_es_term tables;
 * the lightweight preparation writes neither, which used to leave every 1-4 pair across a rotatable
 * bond in the intra energy (repulsive at 1-4 distances). Derive them from the bond table instead.
 * Atom ids in [off, off + natom) are rebased to 0.
 */
static void derive_bond_path_exclusions(sqlite3* db, int off, int natom,
                                        std::set<std::pair<int, int>>& pairs_1213,
                                        std::set<std::pair<int, int>>& pairs_14) {
    std::vector<std::vector<int>> nb(natom);
    {
        SqliteStmt q(db, "SELECT p0, p1 FROM bond" + range_clause("p0", off, natom));
        while (q.step()) {
            int i = q.col_int(0) - off, j = q.col_int(1) - off;
            if (i < 0 || j < 0 || i >= natom || j >= natom) continue;
            nb[i].push_back(j); nb[j].push_back(i);
        }
    }
    for (int a = 0; a < natom; a++) {
        std::vector<int> depth(natom, -1);
        std::vector<int> frontier = {a};
        depth[a] = 0;
        for (int d = 1; d <= 3; d++) {
            std::vector<int> next;
            for (int x : frontier) {
                for (int y : nb[x]) {
                    if (depth[y] >= 0) continue;
                    depth[y] = d;
                    next.push_back(y);
                }
            }
            frontier.swap(next);
        }
        for (int b = a + 1; b < natom; b++) {
            if (depth[b] < 0) continue;
            auto p = std::make_pair(a, b);
            if (depth[b] <= 2) pairs_1213.insert(p);
            else pairs_14.insert(p);
        }
    }
}


/**
 * @brief United-atom charges and formally charged groups of a ligand read from a DMS.
 * charges_ua[i] = charge[i] + charges of the hydrogens bonded to i (hydrogens themselves 0).
 * charged_group[i] = 1 for atoms carrying a formal charge (ud2_formal_charges) and for their
 * resonance partners: same-element terminal atoms on the same heavy neighbour (carboxylate,
 * phosphate, sulfonate oxygens) and, for charged nitrogens, the other nitrogens of the same
 * carbon (amidinium, guanidinium). Atom ids are rebased by off; only [off, off + natom) is read.
 */
/**
 * @brief Ligand atoms eligible for the apolar-environment credit: weakly polar atoms that tolerate
 * burial in a hydrophobic pocket. Polar carbons (C_P), fluorine and sulfur always qualify; nitrogen
 * and oxygen only when they carry no hydrogen, no formal charge, and are of the ether / sulfonyl /
 * nitro / aromatic-N kind. Strong donors and acceptors (hydroxyl, carbonyl, carboxylate) do not.
 */
/**
 * @brief Phenylalanine, tyrosine and tryptophan aromatic ring carbons, by residue and atom name.
 * Tyr CZ and Trp CD1 / CE2 are left out: they carry a heteroatom and are typed C_P, not hydrophobic.
 * Histidine ring carbons are all C_P for the same reason. Amber terminal residue names (NPHE, CTYR,
 * ...) are stripped first.
 */
static bool is_receptor_ring_carbon(const std::string& resname, const std::string& atom_name) {
    static const std::set<std::string> amino_acids = {
        "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","HIE","HID","HIP","ILE","LEU","LYS",
        "MET","PHE","PRO","SER","THR","TRP","TYR","VAL","CYX","ASH","GLH","LYN","CYM"};
    std::string rn = resname;
    if (rn.size() == 4 && (rn[0] == 'N' || rn[0] == 'C') && amino_acids.count(rn.substr(1))) {
        rn = rn.substr(1);
    }
    if (rn == "PHE") {
        return atom_name == "CG" || atom_name == "CD1" || atom_name == "CD2"
            || atom_name == "CE1" || atom_name == "CE2" || atom_name == "CZ";
    }
    if (rn == "TYR") {
        return atom_name == "CG" || atom_name == "CD1" || atom_name == "CD2"
            || atom_name == "CE1" || atom_name == "CE2";
    }
    if (rn == "TRP") {
        return atom_name == "CG" || atom_name == "CD2" || atom_name == "CE3"
            || atom_name == "CZ2" || atom_name == "CZ3" || atom_name == "CH2";
    }
    return false;
}


/**
 * @brief Optional per-ligand annotations for the rescoring terms: aromatic flags
 * (ud2_atom_aromatic) and torsional-strain quadruples (ud2_torsion_penalties). Both tables are
 * written by the ligand preparation; when they are missing the corresponding terms score as zero.
 * Atom ids in [off, off + natom) are rebased to 0.
 */
static void read_ligand_scoring_annotations(sqlite3* db, int off, int natom,
                                            std::vector<int>& out_aromatic,
                                            std::vector<TorsionPenaltyRow>& out_rows) {
    out_aromatic.assign(natom, 0);
    if (table_exists(db, "ud2_atom_aromatic")) {
        SqliteStmt q(db, "SELECT atom_id FROM ud2_atom_aromatic" + range_clause("atom_id", off, natom));
        while (q.step()) {
            int i = q.col_int(0) - off;
            if (i >= 0 && i < natom) out_aromatic[i] = 1;
        }
    }
    out_rows.clear();
    if (!table_exists(db, "ud2_torsion_penalties")) return;
    SqliteStmt q(db, "SELECT atom_i, atom_j, atom_k, atom_l, kind, tolerance, weight_share "
                     "FROM ud2_torsion_penalties" + range_clause("atom_j", off, natom)
                     + " ORDER BY rowid");
    while (q.step()) {
        TorsionPenaltyRow r;
        bool ok = true;
        for (int k = 0; k < 4; k++) {
            r.atoms[k] = q.col_int(k) - off;
            if (r.atoms[k] < 0 || r.atoms[k] >= natom) ok = false;
        }
        if (!ok) continue;  // belongs to another ligand of a merged DMS
        r.kind = q.col_int(4);
        r.tolerance = static_cast<Real>(q.col_dbl(5));
        r.weight = static_cast<Real>(q.col_dbl(6));
        out_rows.push_back(r);
    }
}


static void fill_polar_env_class(int natom, const std::vector<int>& vina_types,
                                 const std::vector<int>& anum,
                                 const std::vector<std::vector<int>>& nb,
                                 const AtomTypeProps& type_props,
                                 const std::vector<int>& formal_group,
                                 std::vector<int>& out) {
    out.assign(natom, 0);
    auto is_h = [&](int i){ return type_props.is_hydrogen[vina_types[i]]; };
    for (int a = 0; a < natom; a++) {
        if (is_h(a)) continue;
        const int t = vina_types[a];
        if (t == VN_TYPE_C_P || t == VN_TYPE_F_H || t == VN_TYPE_S_P) { out[a] = 1; continue; }
        if (formal_group[a]) continue;
        if (t == VN_TYPE_N_P || t == VN_TYPE_N_A) { out[a] = 1; continue; }
        if (t == VN_TYPE_O_P || t == VN_TYPE_O_A) {
            int n_heavy = 0, last = -1;
            for (int x : nb[a]) if (!is_h(x)) { n_heavy++; last = x; }
            if (n_heavy == 2) out[a] = 1;
            else if (n_heavy == 1 && (anum[last] == 7 || anum[last] == 16)) out[a] = 1;
        }
    }
}


static void ligand_charge_annotations(sqlite3* db, int off, int natom, const std::vector<int>& vina_types,
                                      const AtomTypeProps& type_props, const std::vector<Real>& charges,
                                      std::vector<Real>& charges_ua, std::vector<int>& charged_group,
                                      std::vector<int>* polar_env_class = nullptr) {
    std::vector<std::vector<int>> nb(natom);
    {
        SqliteStmt q(db, "SELECT p0, p1 FROM bond" + range_clause("p0", off, natom));
        while (q.step()) {
            int i = q.col_int(0) - off, j = q.col_int(1) - off;
            if (i < 0 || j < 0 || i >= natom || j >= natom) continue;
            nb[i].push_back(j); nb[j].push_back(i);
        }
    }
    std::vector<int> anum(natom, 0);
    {
        SqliteStmt q(db, "SELECT id, anum FROM particle" + range_clause("id", off, natom));
        while (q.step()) {
            int i = q.col_int(0) - off;
            if (i >= 0 && i < natom) anum[i] = q.col_int(1);
        }
    }
    auto is_h = [&](int i){ return type_props.is_hydrogen[vina_types[i]]; };
    charges_ua.assign(natom, Real(0));
    for (int i = 0; i < natom; i++) {
        if (is_h(i)) continue;
        Real q = charges[i];
        for (int j : nb[i]) if (is_h(j)) q += charges[j];
        charges_ua[i] = q;
    }
    charged_group.assign(natom, 0);
    if (polar_env_class) polar_env_class->assign(natom, 0);
    if (!table_exists(db, "ud2_formal_charges")) {
        if (polar_env_class) {
            // no formal charges: every atom counts as neutral for the class test
            std::vector<int> no_charge(natom, 0);
            fill_polar_env_class(natom, vina_types, anum, nb, type_props, no_charge, *polar_env_class);
        }
        return;
    }
    std::vector<int> fc(natom, 0);
    {
        SqliteStmt q(db, "SELECT atom_id, formal_charge FROM ud2_formal_charges" + range_clause("atom_id", off, natom));
        while (q.step()) {
            int i = q.col_int(0) - off;
            if (i >= 0 && i < natom) fc[i] = q.col_int(1);
        }
    }
    auto n_heavy_nb = [&](int i){ int n = 0; for (int j : nb[i]) if (!is_h(j)) n++; return n; };
    // formal_group is the same resonance spreading WITHOUT the zwitterion exception: the
    // apolar-environment class needs nitro / N-oxide oxygens to count as formally charged.
    std::vector<int> formal_group(natom, 0);
    for (int a = 0; a < natom; a++) {
        if (fc[a] == 0 || is_h(a)) continue;
        bool zwitterion = false;
        for (int x : nb[a]) if (fc[x] * fc[a] < 0) zwitterion = true;
        std::vector<int> group = {a};
        for (int x : nb[a]) {
            if (is_h(x)) continue;
            for (int y : nb[x]) {
                if (y == a || is_h(y) || anum[y] != anum[a]) continue;
                if (n_heavy_nb(y) == 1 || anum[a] == 7) group.push_back(y);
            }
        }
        for (int y : group) formal_group[y] = 1;
        if (zwitterion) continue;  // internal zwitterions (nitro, N-oxide) are neutral groups
        for (int y : group) charged_group[y] = 1;
    }
    if (polar_env_class) {
        fill_polar_env_class(natom, vina_types, anum, nb, type_props, formal_group, *polar_env_class);
    }
}

void split_torsions_into_frags(const std::set<int>& root, const std::vector<UDTorsion>& torsions,
                               std::vector<std::set<int>>& out_frags) {
    // The first frag is the root atoms
    std::set<int> frag0;
    for (int i : root){
        frag0.insert(i);
    }

    // use index list
    std::vector<int> range(torsions.size());
    std::iota(range.begin(), range.end(), 0);

    // Step 1: Identify big torsions and add them as fragments
    std::vector<int> range_tmp = range;
    for (int itor : range_tmp) {
        auto& torsion = torsions[itor];
        // Check if either axis atom is in the root set
        if (root.find(torsion.axis[0]) != root.end() || root.find(torsion.axis[1]) != root.end()) {
            range.erase(std::remove(range.begin(), range.end(), itor), range.end());

            frag0.insert(torsion.axis[0]);
            frag0.insert(torsion.axis[1]);

            std::set<int> frag_tmp;
            for (int i : torsion.rotated_atoms){
                frag_tmp.insert(i);
            }
            frag_tmp.insert(torsion.axis[0]);
            frag_tmp.insert(torsion.axis[1]);
            out_frags.push_back(frag_tmp);
        }
    }
    out_frags.push_back(frag0);

    // Step 2: Split existing fragments using other torsions
    for (int itor : range) {
        auto& torsion = torsions[itor];

        for (auto& frag : out_frags) {
            if ((frag.find(torsion.axis[0]) != frag.end()) and (frag.find(torsion.axis[1]) != frag.end())) {
                std::set<int> frag1, frag2;
                std::set<int> tor_set(torsion.rotated_atoms.begin(), torsion.rotated_atoms.end());
                std::set_intersection(frag.begin(), frag.end(),
                                      tor_set.begin(), tor_set.end(),
                                      std::inserter(frag1, frag1.begin()));
                std::set_difference(frag.begin(), frag.end(),
                                    tor_set.begin(), tor_set.end(),
                                    std::inserter(frag2, frag2.begin()));

                frag1.insert(torsion.axis[0]);
                frag1.insert(torsion.axis[1]);
                frag2.insert(torsion.axis[0]);
                frag2.insert(torsion.axis[1]);

                frag = frag1;
                out_frags.push_back(frag2);
                break;
            }
        }
    }
}

/**
 * @brief A torsion stays in the search unless every atom it rotates besides the axis is a hydrogen.
 * Of those hydrogen-only torsions, the N-H of a fixed donor with one hydrogen (e.g. anionic sulfonamide
 * S-N(-)H) stays too. The H-bearing atom is the axis atom listed among the rotated atoms; when neither or
 * both are, the torsion stays.
 */
static bool keep_torsion_in_search(const UDTorsion& t, const std::vector<int>& vina_types,
                                   const AtomTypeProps& type_props) {
    int n_h = 0;
    for (int a : t.rotated_atoms) {
        if (a == t.axis[0] || a == t.axis[1]) continue;
        if (!type_props.is_hydrogen[vina_types[a]]) return true;
        n_h++;
    }
    if (n_h == 0) return true;
    const bool rot0 = std::find(t.rotated_atoms.begin(), t.rotated_atoms.end(), t.axis[0]) != t.rotated_atoms.end();
    const bool rot1 = std::find(t.rotated_atoms.begin(), t.rotated_atoms.end(), t.axis[1]) != t.rotated_atoms.end();
    if (rot0 == rot1) return true;
    const int d = vina_types[rot0 ? t.axis[0] : t.axis[1]];
    return n_h == 1 && type_props.is_donor[d] && !hbond_donor_rotatable(d, 1);
}

/**
 * @brief Moves the hydrogen-only torsions (keep_torsion_in_search) and their dihedrals, in order, from
 * torsions / dihedrals to ff_only_torsions / ff_only_dihedrals, where FF minimisation still rotates them.
 * Called after the intra pairs, so the fragments include every DMS torsion. Returns the number moved.
 */
static int split_ff_only_torsions(UDFlexMol& m, const AtomTypeProps& type_props) {
    std::vector<char> keep(m.torsions.size());
    for (size_t t = 0; t < m.torsions.size(); t++) {
        keep[t] = keep_torsion_in_search(m.torsions[t], m.vina_types, type_props);
    }
    const int n_moved = static_cast<int>(std::count(keep.begin(), keep.end(), 0));
    if (n_moved == 0) return 0;

    std::vector<UDTorsion> torsions;
    std::vector<Real> dihedrals;
    for (size_t t = 0; t < keep.size(); t++) {
        if (keep[t]) {
            torsions.push_back(std::move(m.torsions[t]));
            dihedrals.push_back(m.dihedrals[t]);
        } else {
            m.ff_only_torsions.push_back(std::move(m.torsions[t]));
            m.ff_only_dihedrals.push_back(m.dihedrals[t]);
        }
    }
    m.torsions = std::move(torsions);
    m.dihedrals = std::move(dihedrals);
    return n_moved;
}

namespace {

/// Parse a comma-separated string of integers.
std::vector<int> parse_csv_ints(const char* text) {
    std::vector<int> result;
    if (!text || text[0] == '\0') return result;
    std::string s(text);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = s.find(',', pos);
        if (next == std::string::npos) next = s.size();
        if (next > pos) {
            result.push_back(std::stoi(s.substr(pos, next - pos)));
        }
        pos = next + 1;
    }
    return result;
}

} // anonymous namespace


void read_ligand_dms_full(const std::string& dms_path,
                          UDFlexMol& out_flex,
                          FFMinData& out_ff,
                          const AtomTypeProps& type_props,
                          bool use_tor_lib) {
    spdlog::info("Reading enriched ligand DMS: {}", dms_path);
    SqliteDB db(dms_path);

    // Verify enrichment tables exist
    if (!table_exists(db.db, "ud2_atom_props")) {
        throw std::runtime_error("DMS missing ud2_atom_props table: " + dms_path);
    }

    // --- 1. Read per-atom data ---
    // Coordinates and charges from particle table; vina types from ud2_atom_props
    {
        Real coords_sum[3] = {0};
        read_typed_atoms(db.db, type_props, AtomSource::ligand, [&](SqliteStmt& q, int id, int vina_type, int) {
            if (static_cast<size_t>(id) != out_flex.charges.size())
                throw std::runtime_error(fmt::format("Misaligned ligand ud2_atom_props for atom {}", id));
            Real x = static_cast<Real>(q.col_dbl(1));
            Real y = static_cast<Real>(q.col_dbl(2));
            Real z = static_cast<Real>(q.col_dbl(3));
            Real charge = static_cast<Real>(q.col_dbl(4));

            out_flex.coords.push_back(x);
            out_flex.coords.push_back(y);
            out_flex.coords.push_back(z);
            out_flex.vina_types.push_back(vina_type);
            out_flex.charges.push_back(charge);
            coords_sum[0] += x;
            coords_sum[1] += y;
            coords_sum[2] += z;
        });
        out_flex.natom = static_cast<int>(out_flex.charges.size());
        if (out_flex.natom > 0) {
            out_flex.center[0] = coords_sum[0] / out_flex.natom;
            out_flex.center[1] = coords_sum[1] / out_flex.natom;
            out_flex.center[2] = coords_sum[2] / out_flex.natom;
        }
    }
    spdlog::info("  Ligand atoms: {}", out_flex.natom);

    // Read molecule name from ud2_metadata if available, else derive from filename
    if (table_exists(db.db, "ud2_metadata")) {
        SqliteStmt qm(db.db, "SELECT value FROM ud2_metadata WHERE key = 'molecule_name'");
        if (qm.step()) {
            const char* val = reinterpret_cast<const char*>(sqlite3_column_text(qm.stmt, 0));
            if (val) out_flex.name = val;
        }
    }
    if (out_flex.name.empty()) {
        auto pos = dms_path.find_last_of("/\\");
        std::string basename = (pos == std::string::npos) ? dms_path : dms_path.substr(pos + 1);
        auto dot = basename.rfind('.');
        out_flex.name = (dot != std::string::npos) ? basename.substr(0, dot) : basename;
    }

    // --- 2. Read 1-4 pairs (from pair_12_6_es_term, absent when no FF) ---
    if (table_exists(db.db, "pair_12_6_es_term")) {
        SqliteStmt q(db.db, "SELECT p0, p1 FROM pair_12_6_es_term");
        while (q.step()) {
            int i = q.col_int(0);
            int j = q.col_int(1);
            out_flex.pairs_14.insert(std::make_pair(std::min(i,j), std::max(i,j)));
        }
    }

    // --- 3. Read exclusions (1-2 & 1-3 = all exclusions minus 1-4) ---
    if (table_exists(db.db, "exclusion")) {
        SqliteStmt q(db.db, "SELECT p0, p1 FROM exclusion");
        while (q.step()) {
            int i = q.col_int(0);
            int j = q.col_int(1);
            auto p = std::make_pair(std::min(i,j), std::max(i,j));
            if (out_flex.pairs_14.find(p) == out_flex.pairs_14.end()) {
                out_flex.pairs_1213.insert(p);
            }
        }
    }

    if (out_flex.pairs_1213.empty() && out_flex.pairs_14.empty()) {
        derive_bond_path_exclusions(db.db, 0, out_flex.natom, out_flex.pairs_1213, out_flex.pairs_14);
        spdlog::info("  No exclusion tables in DMS: derived {} 1-2/1-3 and {} 1-4 pairs from bonds",
                     out_flex.pairs_1213.size(), out_flex.pairs_14.size());
    }
    ligand_charge_annotations(db.db, 0, out_flex.natom, out_flex.vina_types, type_props, out_flex.charges,
                              out_flex.charges_ua, out_flex.charged_group, &out_flex.polar_env_class);
    read_ligand_scoring_annotations(db.db, 0, out_flex.natom, out_flex.aromatic, out_flex.torsion_penalties);

    // --- 4. Read root atoms ---
    std::set<int> root_atoms;
    {
        SqliteStmt q(db.db, "SELECT atom_id FROM ud2_root_atoms");
        while (q.step()) {
            root_atoms.insert(q.col_int(0));
        }
    }

    // --- 5. Read torsions ---
    {
        SqliteStmt q(db.db,
            "SELECT torsion_id, atom_i, atom_j, atom_k, atom_l, "
            "       dihedral_value, mobile_atoms "
            "FROM ud2_torsions ORDER BY torsion_id");

        while (q.step()) {
            int tor_id = q.col_int(0);
            UDTorsion torsion;
            torsion.atoms[0] = q.col_int(1);
            torsion.atoms[1] = q.col_int(2);
            torsion.atoms[2] = q.col_int(3);
            torsion.atoms[3] = q.col_int(4);
            torsion.axis[0] = torsion.atoms[1];
            torsion.axis[1] = torsion.atoms[2];

            Real dihedral_deg = static_cast<Real>(q.col_dbl(5));
            out_flex.dihedrals.push_back(dihedral_deg * static_cast<Real>(M_PI / 180.0));

            // Parse mobile atoms from CSV text
            const char* mobile_text = reinterpret_cast<const char*>(
                sqlite3_column_text(q.stmt, 6));
            torsion.rotated_atoms = parse_csv_ints(mobile_text);

            // Read torsion ranges for this torsion
            if (use_tor_lib && table_exists(db.db, "ud2_torsion_ranges")) {
                SqliteStmt qr(db.db,
                    "SELECT range_lo, range_hi FROM ud2_torsion_ranges "
                    "WHERE torsion_id = ? ORDER BY rowid");
                sqlite3_bind_int(qr.stmt, 1, tor_id);
                while (qr.step()) {
                    Real lo = static_cast<Real>(qr.col_dbl(0) * M_PI / 180.0);
                    Real hi = static_cast<Real>(qr.col_dbl(1) * M_PI / 180.0);
                    if (lo < hi) {
                        torsion.range_list.push_back(lo);
                        torsion.range_list.push_back(hi);
                    } else if (lo > 0 && hi < 0) {
                        torsion.range_list.push_back(lo);
                        torsion.range_list.push_back(static_cast<Real>(M_PI));
                        torsion.range_list.push_back(static_cast<Real>(-M_PI));
                        torsion.range_list.push_back(hi);
                    } else {
                        spdlog::critical("DMS torsion range error: lo={}, hi={}", lo, hi);
                    }
                }
            }
            if (torsion.range_list.empty()) {
                torsion.range_list.push_back(static_cast<Real>(-M_PI));
                torsion.range_list.push_back(static_cast<Real>(M_PI));
            }

            out_flex.torsions.push_back(torsion);
        }
    }
    spdlog::info("  Torsions: {}", out_flex.torsions.size());

    // --- 6. Compute fragments, then intra_pairs ---
    {
        std::vector<std::set<int>> frags;
        split_torsions_into_frags(root_atoms, out_flex.torsions, frags);

        for (int i = 0; i < out_flex.natom; i++) {
            // Hydrogens contribute exactly zero to the Vina pair energy, so a pair that
            // involves one is dead weight in every intra loop (about three quarters of them).
            if (type_props.is_hydrogen[out_flex.vina_types[i]]) continue;
            for (int j = i + 1; j < out_flex.natom; j++) {
                if (type_props.is_hydrogen[out_flex.vina_types[j]]) continue;
                auto p = std::make_pair(i, j);
                if (out_flex.pairs_1213.find(p) == out_flex.pairs_1213.end() &&
                    out_flex.pairs_14.find(p) == out_flex.pairs_14.end() &&
                    !checkInAnySameSet(frags, i, j)) {
                    out_flex.intra_pairs.push_back(i);
                    out_flex.intra_pairs.push_back(j);
                }
            }
        }
    }
    spdlog::info("  Intra pairs: {}", out_flex.intra_pairs.size() / 2);
    const int n_ff_only = split_ff_only_torsions(out_flex, type_props);
    if (n_ff_only > 0) {
        spdlog::info("  {} hydrogen-only torsions removed from the search (kept for FF minimisation)", n_ff_only);
    }
    // Note: inter_pairs are computed later when receptor is also available

    // --- 7. Read FF params for FF minimization (DockTask::run reads them again and warns) ---
    read_ligand_dms(dms_path, out_ff, false);

    // --- 8. Extension tables (register_table_reader: ud2_bias in ext/bias/bias_reader.cpp, ud2_ring_bias in
    //        ext/bias/ring_reader.cpp), when present ---
    read_registered_tables(db.db, TableScope{0, out_flex.natom, false}, out_flex);
}


Box receptor_read_box(const DockParam& params, const std::string& ligand_path, bool score_task) {
    Box box = params.box;
    // Fixed scoring loads its receptor before the individual batches and ranks.
    // Expand only its read bounds. Keep the ordinary search and FF crops intact.
    if (score_task && params.ff_minimize_steps == 0) {
        auto include = [&](Real x, Real y, Real z) {
            box.x_lo = std::min(box.x_lo, x); box.x_hi = std::max(box.x_hi, x);
            box.y_lo = std::min(box.y_lo, y); box.y_hi = std::max(box.y_hi, y);
            box.z_lo = std::min(box.z_lo, z); box.z_hi = std::max(box.z_hi, z);
        };
        if (params.selected_poses.empty()) {
            SqliteDB db(ligand_path);
            SqliteStmt atoms(db.db, "SELECT x, y, z FROM particle");
            while (atoms.step()) include(atoms.col_dbl(0), atoms.col_dbl(1), atoms.col_dbl(2));
        } else {
            SqliteDB db(params.selected_poses);
            SqliteStmt ranks(db.db, "SELECT xyz FROM selected_poses");
            while (ranks.step()) {
                std::istringstream xyz(ranks.col_str(0));
                Real x, y, z;
                while (xyz >> x >> y >> z) include(x, y, z);
            }
        }
    }
    constexpr Real cutoff = 8;
    box.x_lo -= cutoff; box.x_hi += cutoff;
    box.y_lo -= cutoff; box.y_hi += cutoff;
    box.z_lo -= cutoff; box.z_hi += cutoff;
    return box;
}

void read_receptor_dms_full(const std::string& dms_path,
                            const Box& box,
                            UDFixMol& out_fix,
                            FFMinData& out_ff,
                            const AtomTypeProps& type_props) {
    spdlog::info("Reading enriched receptor DMS: {}", dms_path);
    SqliteDB db(dms_path);

    // Keep all H coordinates for donor geometry, even outside the heavy-atom crop.
    struct HCoord { Real x, y, z, q; };
    std::unordered_map<int, HCoord> h_atoms;
    std::unordered_map<int, int> dms_id_to_compact;
    {
        int compact_idx = 0;
        std::map<ResidueKey, int> res_map;
        read_typed_atoms(db.db, type_props, AtomSource::receptor, [&](SqliteStmt& q, int dms_id, int vina_type, int) {
            Real x = static_cast<Real>(q.col_dbl(1));
            Real y = static_cast<Real>(q.col_dbl(2));
            Real z = static_cast<Real>(q.col_dbl(3));

            if (type_props.is_hydrogen[vina_type]) {
                h_atoms[dms_id] = {x, y, z, static_cast<Real>(q.col_dbl(4))};
                return;
            }
            if (!box.is_inside(x, y, z)) return;

            out_fix.coords.push_back(x);
            out_fix.coords.push_back(y);
            out_fix.coords.push_back(z);
            out_fix.vina_types.push_back(vina_type);
            out_fix.charges.push_back(static_cast<Real>(q.col_dbl(4)));
            out_fix.arom_ring_c.push_back(
                (vina_type == VN_TYPE_C_H && is_receptor_ring_carbon(q.col_str(6), q.col_str(9))) ? 1 : 0);
            dms_id_to_compact[dms_id] = compact_idx++;

            std::string chain = q.col_str(8);
            if (chain.empty()) chain = "A";
            ResidueKey key{chain, q.col_int(7), q.col_str(6)};
            auto it = res_map.find(key);
            int res_idx;
            if (it == res_map.end()) {
                res_idx = static_cast<int>(out_fix.residues.size());
                res_map[key] = res_idx;
                out_fix.residues.push_back(key);
            } else {
                res_idx = it->second;
            }
            out_fix.atom_to_residue.push_back(res_idx);
        });
    }

    out_fix.natom = static_cast<int>(out_fix.charges.size());
    spdlog::info("  Receptor atoms in box: {}", out_fix.natom);
    spdlog::info("  Receptor residues in box: {}", out_fix.residues.size());

    // Build RecDonorHTopo: receptor donor-H side table for angular HBond scoring
    if (out_fix.natom > 0) {
        out_fix.charges_ua = out_fix.charges;  // heavy-atom charges, hydrogens folded in below

        // Read bond table, collect bonded H coords per compacted donor and one
        //         bonded heavy neighbour (antecedent) per compacted atom
        std::vector<std::vector<Real>> h_coords_per_atom(out_fix.natom);
        std::vector<int> antecedent(out_fix.natom, -1);
        {
            SqliteStmt q(db.db, "SELECT p0, p1 FROM bond");
            while (q.step()) {
                int p0 = q.col_int(0);
                int p1 = q.col_int(1);
                {
                    auto it0 = dms_id_to_compact.find(p0);
                    auto it1 = dms_id_to_compact.find(p1);
                    if (it0 != dms_id_to_compact.end() && it1 != dms_id_to_compact.end()) {
                        if (antecedent[it0->second] < 0) antecedent[it0->second] = it1->second;
                        if (antecedent[it1->second] < 0) antecedent[it1->second] = it0->second;
                    }
                }
                // Check both bond orientations: (heavy, H) or (H, heavy)
                auto try_bond = [&](int heavy_id, int h_id) {
                    auto it_heavy = dms_id_to_compact.find(heavy_id);
                    if (it_heavy == dms_id_to_compact.end()) return;
                    auto it_h = h_atoms.find(h_id);
                    if (it_h == h_atoms.end()) return;
                    int ci = it_heavy->second;
                    out_fix.charges_ua[ci] += it_h->second.q;
                    if (type_props.is_donor[out_fix.vina_types[ci]]) {
                        h_coords_per_atom[ci].push_back(it_h->second.x);
                        h_coords_per_atom[ci].push_back(it_h->second.y);
                        h_coords_per_atom[ci].push_back(it_h->second.z);
                    }
                };
                try_bond(p0, p1);
                try_bond(p1, p0);
            }
        }

        // Step 3: Build CSR arrays
        auto& rh = out_fix.rec_donor_h;
        rh.natom = out_fix.natom;
        rh.h_start = new int[out_fix.natom + 1]();
        for (int i = 0; i < out_fix.natom; i++) {
            rh.h_start[i + 1] = rh.h_start[i]
                                 + static_cast<int>(h_coords_per_atom[i].size()) / 3;
        }
        rh.total_h = rh.h_start[out_fix.natom];
        rh.antecedent = new int[out_fix.natom];
        for (int i = 0; i < out_fix.natom; i++) rh.antecedent[i] = antecedent[i];
        rh.h_coords = new Real[std::max(rh.total_h * 3, 1)];
        for (int i = 0; i < out_fix.natom; i++) {
            int offset = rh.h_start[i] * 3;
            for (size_t j = 0; j < h_coords_per_atom[i].size(); j++) {
                rh.h_coords[offset + j] = h_coords_per_atom[i][j];
            }
        }

        // Step 4: free-rotor donors (cone hydrogen) vs fixed donors (explicit hydrogens)
        rh.donor_rotatable = new int[out_fix.natom];
        int n_donors_with_h = 0, n_rotatable = 0;
        for (int i = 0; i < rh.natom; i++) {
            const int n_h = rh.h_start[i + 1] - rh.h_start[i];
            if (n_h > 0) n_donors_with_h++;
            const Real* D = out_fix.coords.data() + i * 3;
            const Real* X = rh.antecedent[i] >= 0 ? out_fix.coords.data() + rh.antecedent[i] * 3 : nullptr;
            const Real* H1 = n_h >= 1 ? rh.h_coords + rh.h_start[i] * 3 : nullptr;
            const Real* H2 = n_h >= 2 ? rh.h_coords + (rh.h_start[i] + 1) * 3 : nullptr;
            rh.donor_rotatable[i] = hbond_donor_rotatable_geom(out_fix.vina_types[i], n_h, D, X, H1, H2) ? 1 : 0;
            n_rotatable += rh.donor_rotatable[i];
        }
        spdlog::info("  Receptor donor-H topology: {} donors with {} bonded H total, {} free-rotor donors",
                     n_donors_with_h, rh.total_h, n_rotatable);
    }

    // Read FF params for FF minimization
    read_receptor_dms(dms_path, out_ff);
    spdlog::info("Receptor DMS loaded successfully.");
}


// ===================== Multi-ligand merged DMS =====================

bool is_multi_ligand_dms(const std::string& dms_path) {
    try {
        SqliteDB db(dms_path);
        return table_exists(db.db, "ud2_molecules");
    } catch (...) {
        return false;
    }
}


/// Molecule boundary info from ud2_molecules table.
struct MolBoundary {
    int molecule_id;
    std::string mol_name;
    int atom_offset;
    int natom;
};

/// Read molecule boundaries from merged DMS.
static std::vector<MolBoundary> read_mol_boundaries(sqlite3* db) {
    std::vector<MolBoundary> result;
    SqliteStmt q(db,
        "SELECT molecule_id, mol_name, atom_offset, natom "
        "FROM ud2_molecules ORDER BY molecule_id");
    while (q.step()) {
        MolBoundary mb;
        mb.molecule_id = read_index(q, 0, "ud2_molecules.molecule_id");
        const char* name = reinterpret_cast<const char*>(
            sqlite3_column_text(q.stmt, 1));
        mb.mol_name = name ? name : "";
        mb.atom_offset = read_index(q, 2, "ud2_molecules.atom_offset");
        mb.natom = read_index(q, 3, "ud2_molecules.natom");
        if (!mb.natom || mb.atom_offset > std::numeric_limits<int>::max() - mb.natom ||
            (!result.empty() && mb.molecule_id == result.back().molecule_id))
            throw std::runtime_error(fmt::format("Invalid ud2_molecules boundary for molecule {}", mb.molecule_id));
        result.push_back(mb);
    }
    return result;
}

static Real checked_dh_length(const Real* d, const Real* h) {
    const Real r = std::hypot(d[0]-h[0], d[1]-h[1], d[2]-h[2]);
    if (!(r >= 0.5 && r <= 1.5))
        throw std::runtime_error("Invalid D-H bond length for receptor_hbond");
    return r;
}

// Input atom types and coordinates are validated by the DMS reader before any
// batch reordering. Use bonds (not a distance search) to identify actual H and X.
static size_t ligand_donor_pairs(sqlite3* db, const UDFlexMolList& ligands,
                                 const std::vector<MolBoundary>& bounds,
                                 const AtomTypeProps& types, std::vector<std::vector<int>>& rows) {
    std::unordered_map<int,std::vector<int>> neighbors;
    SqliteStmt bonds(db, "SELECT p0,p1 FROM bond");
    while (bonds.step()) {
        const int a = read_index(bonds, 0, "bond.p0");
        const int b = read_index(bonds, 1, "bond.p1");
        neighbors[a].push_back(b);
        neighbors[b].push_back(a);
    }
    size_t cones = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].empty()) continue;
        const auto& m = ligands[i];
        const int off = bounds[i].atom_offset;
        if (m.coords.size() != size_t(m.natom)*3)
            throw std::runtime_error("Missing ligand donor coordinates");
        auto xyz = [&](int atom) { return m.coords.data()+3*atom; };
        std::vector<int> pairs;
        for (int d : rows[i]) {
            const int t = m.vina_types.at(d);
            if (!types.is_donor[t] || t == VN_TYPE_Met_D)
                throw std::runtime_error("Expected a typed ligand N/O donor at " + std::to_string(off+d));
            auto& linked = neighbors[off+d];
            std::sort(linked.begin(),linked.end());
            std::vector<int> hs;
            int x = -1, heavy = 0, previous = -1;
            for (int id : linked) {
                const int j = id-off;
                if (j < 0 || j >= m.natom || j == d || id == previous)
                    throw std::runtime_error("Invalid ligand donor bond at " + std::to_string(off+d));
                previous = id;
                if (types.is_hydrogen[m.vina_types.at(j)]) {
                    if (neighbors.at(id).size() != 1)
                        throw std::runtime_error("Shared ligand donor H at " + std::to_string(id));
                    checked_dh_length(xyz(d), xyz(j));
                    hs.push_back(j);
                } else {
                    x = j;
                    ++heavy;
                }
            }
            if (hs.empty() || hs.size() > 3)
                throw std::runtime_error("Expected 1-3 explicit ligand donor H at " + std::to_string(off+d));
            // Several heavy neighbors give no unique rotation axis. Planar
            // NH2 also retains both explicit H, as in the native geometry test.
            if (heavy == 1 && hbond_donor_rotatable_geom(t, static_cast<int>(hs.size()),
                    xyz(d),xyz(x),xyz(hs.front()),hs.size()>1 ? xyz(hs[1]) : nullptr)) {
                if (!(std::hypot(xyz(d)[0]-xyz(x)[0],xyz(d)[1]-xyz(x)[1],xyz(d)[2]-xyz(x)[2]) > 1e-6))
                    throw std::runtime_error("Invalid ligand donor axis at " + std::to_string(off+d));
                pairs.insert(pairs.end(), {d, -1-x});
                ++cones;
            } else {
                for (int h : hs) pairs.insert(pairs.end(), {d, h});
            }
        }
        rows[i] = std::move(pairs);
    }
    return cones;
}

namespace {

struct ResolvedHBondSite {
    ReceptorHBondSite geometry;
    int id, nh, antecedent;
    std::string hids;
};

ResolvedHBondSite resolve_hbond_site(SqliteDB& receptor, const AtomTypeProps& types,
                                     const std::string& spec, bool reverse) {
    std::istringstream input(spec);
    std::array<std::string, 4> fields;
    for (auto& field : fields) {
        if (!std::getline(input, field, ':') || field.empty())
            throw std::invalid_argument("Expected chain:resid:resname:atom and optional donor H");
    }
    std::string hname;
    if (!input.eof() && (reverse || !std::getline(input,hname,':') || hname.empty() || !input.eof()))
        throw std::invalid_argument("Invalid receptor_hbond selector: " + spec);
    int resid;
    const auto& res = fields[1];
    const auto parsed = std::from_chars(res.data(), res.data() + res.size(), resid);
    if (parsed.ec != std::errc{} || parsed.ptr != res.data() + res.size())
        throw std::invalid_argument("Invalid receptor_hbond residue: " + spec);

    // The cropped receptor has discarded explicit H atoms and renumbered its
    // heavy atoms. Use original enriched particle IDs for both directions.
    std::array<Real,12> dh{};
    int site_type = -1;
    auto read_atom = [&](const std::string& name, int slot) {
        SqliteStmt q(receptor.db,
            "SELECT p.id, p.anum, a.vina_type, p.x, p.y, p.z FROM particle p "
            "LEFT JOIN ud2_atom_props a ON a.atom_id=p.id "
            "WHERE p.chain=? AND p.resid=? AND p.resname=? AND p.name=?");
        sqlite3_bind_text(q.stmt, 1, fields[0].c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_int(q.stmt, 2, resid);
        sqlite3_bind_text(q.stmt, 3, fields[2].c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_text(q.stmt, 4, name.c_str(), -1, SQLITE_STATIC);
        if (!q.step()) throw std::runtime_error("Missing " + name + " for receptor_hbond " + spec);
        const int id = read_index(q, 0, "particle.id");
        const int anum = read_index(q, 1, "particle.anum");
        const int type = read_index(q, 2, "ud2_atom_props.vina_type");
        if (type >= types.num_types || type > VN_TYPE_Met_D ||
            !matches_element(type, anum, AtomSource::receptor) ||
            (slot == 0 ? (!(reverse ? types.is_acceptor[type] : types.is_donor[type]) ||
                          (anum != 7 && anum != 8)) : anum != 1) ||
            !finite_fields(q, 3))
            throw std::runtime_error("Invalid typed atom or coordinates for receptor_hbond " + spec);
        if (slot == 0) site_type = type;
        for (int k = 0; k < 3; ++k) dh[3 * slot + k] = static_cast<Real>(q.col_dbl(3 + k));
        if (q.step()) throw std::runtime_error("Ambiguous " + name + " for receptor_hbond " + spec);
        return id;
    };
    const int site = read_atom(fields[3], 0);
    std::vector<int> hydrogens;
    int heavy = 0, antecedent = -1;
    std::array<Real,3> x{};
    if (!reverse && !hname.empty()) {
        hydrogens.push_back(read_atom(hname, 1));
    } else if (!reverse) {
        SqliteStmt linked(receptor.db,
            "SELECT p.id,p.anum,p.name,p.x,p.y,p.z FROM bond b LEFT JOIN particle p ON "
            "p.id=CASE WHEN b.p0=?1 THEN b.p1 ELSE b.p0 END "
            "WHERE b.p0=?1 OR b.p1=?1 ORDER BY p.id");
        sqlite3_bind_int(linked.stmt, 1, site);
        while (linked.step()) {
            const int id = read_index(linked, 0, "particle.id");
            const int anum = read_index(linked, 1, "particle.anum");
            if (anum != 1) {
                if (anum < 2 || anum > 118 || id == site || id == antecedent || !finite_fields(linked,3))
                    throw std::runtime_error("Invalid donor antecedent for bias.donor " + spec);
                ++heavy;
                antecedent = id;
                for (int k = 0; k < 3; ++k) x[k] = static_cast<Real>(linked.col_dbl(3+k));
                continue;
            }
            if (hydrogens.size() >= 3 || read_atom(linked.col_str(2), int(hydrogens.size())+1) != id)
                throw std::runtime_error("Invalid bonded H for bias.donor " + spec);
            hydrogens.push_back(id);
        }
        if (hydrogens.empty()) throw std::runtime_error("Missing explicit H for bias.donor " + spec);
    }
    std::string hids;
    for (size_t i = 0; i < hydrogens.size(); ++i) {
        const int h = hydrogens[i];
        SqliteStmt bond(receptor.db, "SELECT p0,p1 FROM bond WHERE p0=?1 OR p1=?1");
        sqlite3_bind_int(bond.stmt, 1, h);
        if (!bond.step())
            throw std::runtime_error("Missing explicit bond for bias.donor " + spec);
        const int p0 = read_index(bond, 0, "bond.p0");
        const int p1 = read_index(bond, 1, "bond.p1");
        if (!((p0 == h && p1 == site) || (p0 == site && p1 == h)) || bond.step())
            throw std::runtime_error("Expected exactly one bond from H to donor for bias.donor " + spec);
        checked_dh_length(dh.data(),dh.data()+3*(i+1));
        if (i) hids += ",";
        hids += std::to_string(h);
    }

    // Only automatic mode considers a cone. Validate all prepared H first,
    // then represent every mobile H on the same axis by one optimum per A.
    const bool receptor_cone = heavy == 1 &&
        hbond_donor_rotatable_geom(site_type, static_cast<int>(hydrogens.size()),
                                   dh.data(), x.data(), dh.data()+3,
                                   hydrogens.size()>1 ? dh.data()+6 : nullptr);
    if (receptor_cone) {
        if (!(std::hypot(dh[0]-x[0],dh[1]-x[1],dh[2]-x[2]) > 1e-6))
            throw std::runtime_error("Invalid donor axis for bias.donor " + spec);
        std::fill(dh.begin()+3, dh.end(), Real(0));
        std::copy(x.begin(), x.end(), dh.begin()+3);
    }

    ResolvedHBondSite result{{}, site, static_cast<int>(hydrogens.size()),
                             heavy == 1 ? antecedent : -1, hids};
    std::copy(dh.begin(), dh.end(), result.geometry.dh);
    result.geometry.nh = receptor_cone ? 1 : result.nh;
    result.geometry.cone = receptor_cone;
    return result;
}

struct HBondPartners {
    std::vector<std::vector<int>> rows;
    size_t count = 0, empty = 0, pairs = 0, cones = 0;
};

HBondPartners read_hbond_partners(SqliteDB& ligand, const UDFlexMolList& ligands,
                                  const AtomTypeProps& types, bool reverse) {
    const std::string table = reverse ? "ud2_hbond_donor" : "ud2_hbond_acceptor";
    if (!table_exists(ligand.db, table.c_str()))
        throw std::runtime_error("receptor_hbond requires the ligand " + table + " table");
    std::vector<MolBoundary> bounds;
    if (table_exists(ligand.db, "ud2_molecules")) bounds = read_mol_boundaries(ligand.db);
    else if (ligands.size() == 1) bounds.push_back({0, "", 0, ligands.front().natom});
    if (bounds.empty() || bounds.size() != ligands.size())
        throw std::runtime_error("Ligand count mismatch loading " + table);
    std::map<int, size_t> starts;
    for (size_t i = 0; i < bounds.size(); ++i) {
        if (bounds[i].natom != ligands[i].natom ||
            !starts.emplace(bounds[i].atom_offset, i).second)
            throw std::runtime_error("Invalid ligand atom ranges loading " + table);
    }
    std::vector<std::vector<int>> candidates(ligands.size());
    SqliteStmt rows(ligand.db, "SELECT atom_id FROM " + table + " ORDER BY atom_id");
    size_t count = 0;
    while (rows.step()) {
        const int id = read_index(rows, 0, "H-bond candidate atom_id");
        auto it = starts.upper_bound(id);
        if (it == starts.begin()) throw std::runtime_error("Orphan " + table + ".atom_id");
        const size_t i = std::prev(it)->second;
        const int atom = id - bounds[i].atom_offset;
        if (atom >= bounds[i].natom || types.is_hydrogen[ligands[i].vina_types.at(atom)] ||
            (!candidates[i].empty() && candidates[i].back() == atom))
            throw std::runtime_error("Invalid or repeated " + table + ".atom_id " + std::to_string(id));
        candidates[i].push_back(atom);
        ++count;
    }
    HBondPartners result;
    result.count = count;
    if (reverse) result.cones = ligand_donor_pairs(ligand.db, ligands, bounds, types, candidates);
    for (const auto& row : candidates) {
        if (row.empty()) ++result.empty;
        if (reverse) result.pairs += row.size()/2;
    }
    result.rows = std::move(candidates);
    return result;
}

} // anonymous namespace

void read_receptor_hbond_bias(const std::string& receptor_path, const std::string& ligand_path,
                              DockParam& params, UDFlexMolList& ligands, const AtomTypeProps& types) {
    const bool multi = !params.hbond_sites.empty();
    if (multi && (!params.hbond_donor.empty() || !params.hbond_acceptor.empty() ||
                  params.hbond_sites.size() > MAX_HBOND_SITES))
        throw std::invalid_argument("Invalid receptor_hbond site list or conflicting single-site options");
    const auto single = std::make_pair(params.hbond_donor, params.hbond_acceptor);
    const auto n = multi ? params.hbond_sites.size() : size_t(1);
    SqliteDB receptor(receptor_path), ligand(ligand_path);
    std::set<int> distinct;
    std::vector<ReceptorHBondSite> resolved;
    HBondPartners donors, acceptors;
    bool need_donors = false, need_acceptors = false;
    for (size_t i=0; i<n; ++i) {
        const auto& site = multi ? params.hbond_sites[i] : single;
        if (site.first.empty() == site.second.empty())
            throw std::invalid_argument("Specify exactly one donor or acceptor for each receptor site");
        const bool reverse = !site.second.empty();
        const auto& spec = reverse ? site.second : site.first;
        const auto r = resolve_hbond_site(receptor, types, spec, reverse);
        if (!distinct.insert(r.id).second)
            throw std::invalid_argument("Duplicate receptor_hbond particle for " + spec);
        resolved.push_back(r.geometry);
        if (reverse) {
            if (!need_donors) donors = read_hbond_partners(ligand, ligands, types, true);
            need_donors = true;
            spdlog::info("receptor_hbond acceptor={} A={} donors={} zero_row_ligands={} explicit_pairs={} cones={}",
                         spec,r.id,donors.count,donors.empty,donors.pairs-donors.cones,donors.cones);
        } else {
            if (!need_acceptors) acceptors = read_hbond_partners(ligand, ligands, types, false);
            need_acceptors = true;
            spdlog::info("receptor_hbond donor={} D={} H={} n_H={} acceptors={} zero_row_ligands={} cone={} X={}",
                         spec,r.id,r.hids,r.nh,acceptors.count,acceptors.empty,r.geometry.cone,r.antecedent);
        }
    }
    // Publish only after all sites and both partner tables have been validated.
    for (size_t i=0; i<ligands.size(); ++i) {
        auto& m = ligands[i];
        if (need_donors) m.hbond_donor_pairs = std::move(donors.rows[i]);
        else m.hbond_donor_pairs.clear();
        if (need_acceptors) m.hbond_acceptors = std::move(acceptors.rows[i]);
        else m.hbond_acceptors.clear();
    }
    const ReceptorHBondSite legacy = multi ? ReceptorHBondSite{} : resolved.front();
    std::copy_n(legacy.dh, 12, params.hbond_dh);
    params.hbond_nh = legacy.nh;
    params.hbond_receptor_cone = legacy.cone;
    if (multi) {
        params.hbond_resolved = std::move(resolved);
        spdlog::info("receptor_hbond sites={} aggregation={}",n,params.hbond_max ? "max" : "sum");
    } else {
        params.hbond_resolved.clear();
    }
}


namespace {

// Read the original particles, before receptor cropping or any ligand batch reorder.
CationSite resolve_cation_site(sqlite3* db, const std::string& spec, std::set<int>& anchors) {
    std::istringstream input(spec);
    std::string chain, number, residue;
    if (!std::getline(input, chain, ':') || chain.empty() || !std::getline(input, number, ':') ||
        !std::getline(input, residue, ':') || !input.eof() || (residue != "ARG" && residue != "LYS"))
        throw std::invalid_argument("Expected CHAIN:RESID:ARG or CHAIN:RESID:LYS for receptor_cation_pi");
    int resid;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), resid);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size())
        throw std::invalid_argument("Invalid cation residue: " + spec);

    const bool arg = residue == "ARG";
    const char* anchor = arg ? "CZ" : "CE";
    std::map<std::string,int> atoms;
    std::array<double,3> sum{};
    SqliteStmt q(db, "SELECT p.name,p.id,p.anum,a.vina_type,p.x,p.y,p.z FROM particle p "
                     "LEFT JOIN ud2_atom_props a ON a.atom_id=p.id "
                     "WHERE p.chain=? AND p.resid=? AND p.resname=?");
    sqlite3_bind_text(q.stmt, 1, chain.data(), static_cast<int>(chain.size()), SQLITE_STATIC);
    sqlite3_bind_int(q.stmt, 2, resid);
    sqlite3_bind_text(q.stmt, 3, residue.c_str(), -1, SQLITE_STATIC);
    while (q.step()) {
        const std::string name = q.col_str(0);
        const bool nitrogen = arg ? (name == "NE" || name == "NH1" || name == "NH2") : name == "NZ";
        if (!nitrogen && name != anchor) continue;
        const int id = read_index(q, 1, "particle.id");
        const int anum = read_index(q, 2, "particle.anum");
        const int type = read_index(q, 3, "ud2_atom_props.vina_type");
        if (!atoms.emplace(name,id).second || anum != (nitrogen ? 7 : 6) ||
            type > VN_TYPE_Met_D || !matches_element(type, anum, AtomSource::receptor) ||
            (nitrogen && type != VN_TYPE_N_D && type != VN_TYPE_N_DA) || !finite_fields(q, 4))
            throw std::runtime_error("Ambiguous or invalid receptor_cation_pi atom " + spec + ":" + name);
        if (nitrogen) for (int j=0; j<3; ++j) sum[j] += q.col_dbl(4+j);
    }
    if (atoms.size() != (arg ? 4u : 2u))
        throw std::runtime_error("Incomplete receptor_cation_pi site " + spec);
    const int carbon = atoms.at(anchor);
    if (!anchors.insert(carbon).second)
        throw std::invalid_argument("Duplicate receptor_cation_pi site " + spec);
    SqliteStmt edges(db, "SELECT CASE WHEN p0=?1 THEN p1 ELSE p0 END FROM bond WHERE p0=?1 OR p1=?1");
    sqlite3_bind_int(edges.stmt, 1, carbon);
    std::set<int> linked;
    while (edges.step()) {
        if (!linked.insert(read_index(edges, 0, "cation bond")).second)
            throw std::runtime_error("Duplicate cation bond in " + spec);
    }
    for (const auto& atom : atoms)
        if (atom.first != anchor && !linked.count(atom.second))
            throw std::runtime_error("Missing cation bond to " + atom.first + " in " + spec);
    CationSite result{};
    for (int j=0; j<3; ++j) result.xyz[j] = static_cast<Real>(sum[j] / (arg ? 3 : 1));
    return result;
}

struct RingAtom {
    int id;
    std::array<double,3> xyz;
};

// Use the oriented polygon area, not a single atom triplet. The sign of the
// normal is arbitrary because both ring faces participate in the interaction.
AromaticFrame aromatic_frame(const std::vector<std::string>& cycle,
                             const std::map<std::string,RingAtom>& atoms,
                             const std::string& spec) {
    std::array<double,3> center{}, normal{};
    for (const auto& name : cycle) {
        const auto& xyz = atoms.at(name).xyz;
        for (int j=0; j<3; ++j) center[j] += xyz[j] / cycle.size();
    }
    for (size_t i=0; i<cycle.size(); ++i) {
        const auto& a = atoms.at(cycle[i]).xyz;
        const auto& b = atoms.at(cycle[(i+1)%cycle.size()]).xyz;
        for (int j=0; j<3; ++j) {
            const int u=(j+1)%3, v=(j+2)%3;
            normal[j] += (a[u]-center[u])*(b[v]-center[v]) - (a[v]-center[v])*(b[u]-center[u]);
        }
    }
    const double length = std::sqrt(normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2]);
    if (!(length > 1e-5) || !std::isfinite(length))
        throw std::runtime_error("Degenerate aromatic ring in " + spec);
    AromaticFrame result{};
    for (int j=0; j<3; ++j) {
        result.c[j] = static_cast<Real>(center[j]);
        result.n[j] = static_cast<Real>(normal[j]/length);
    }
    for (const auto& name : cycle) {
        const auto& xyz = atoms.at(name).xyz;
        double height = 0;
        for (int j=0; j<3; ++j) height += (xyz[j]-center[j])*result.n[j];
        if (std::abs(height) > 0.3)
            throw std::runtime_error("Nonplanar aromatic ring in " + spec);
    }
    return result;
}

AromaticSite resolve_aromatic_site(sqlite3* db, const std::string& spec, PiGeometry geometry,
                                   std::set<int>& anchors) {
    std::istringstream input(spec);
    std::string chain, number, residue;
    if (!std::getline(input, chain, ':') || chain.empty() || !std::getline(input, number, ':') ||
        !std::getline(input, residue, ':') || !input.eof())
        throw std::invalid_argument("Expected CHAIN:RESID:RESNAME for receptor_pi_pi");
    int resid;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), resid);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size())
        throw std::invalid_argument("Invalid aromatic residue: " + spec);
    std::vector<std::vector<std::string>> cycles;
    if (residue == "PHE" || residue == "TYR")
        cycles = {{"CG","CD1","CE1","CZ","CE2","CD2"}};
    else if (residue == "TRP")
        cycles = {{"CG","CD1","NE1","CE2","CD2"}, {"CD2","CE2","CZ2","CH2","CZ3","CE3"}};
    else if (residue == "HIS")
        cycles = {{"CG","ND1","CE1","NE2","CD2"}};
    else
        throw std::invalid_argument("Expected PHE, TYR, TRP or neutral HIS in " + spec);
    std::set<std::string> names;
    for (const auto& cycle : cycles) names.insert(cycle.begin(),cycle.end());
    std::map<std::string,RingAtom> atoms;
    std::set<int> ids, hydrogens;
    int donor = -1, acceptor = -1;
    double charge = 0;
    SqliteStmt q(db, "SELECT p.name,p.id,p.anum,a.vina_type,p.x,p.y,p.z,p.charge,p.formal_charge "
                     "FROM particle p LEFT JOIN ud2_atom_props a ON a.atom_id=p.id "
                     "WHERE p.chain=? AND p.resid=? AND p.resname=?");
    sqlite3_bind_text(q.stmt, 1, chain.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(q.stmt, 2, resid);
    sqlite3_bind_text(q.stmt, 3, residue.c_str(), -1, SQLITE_STATIC);
    while (q.step()) {
        const std::string name = q.col_str(0);
        if (residue == "HIS") {
            if (!finite_fields(q,7)) throw std::runtime_error("Invalid histidine charge in " + spec);
            charge += q.col_dbl(7);
            if (q.col_int(2) == 1) hydrogens.insert(read_index(q,1,"particle.id"));
        }
        if (!names.count(name)) continue;
        const int id = read_index(q,1,"particle.id");
        const int anum = read_index(q,2,"particle.anum");
        const int type = read_index(q,3,"ud2_atom_props.vina_type");
        const bool nitrogen = name[0] == 'N';
        if (!ids.insert(id).second || !atoms.emplace(name,RingAtom{id,{q.col_dbl(4),q.col_dbl(5),q.col_dbl(6)}}).second ||
            anum != (nitrogen ? 7 : 6) || type > VN_TYPE_Met_D ||
            !matches_element(type,anum,AtomSource::receptor) || !finite_fields(q,4) ||
            (residue == "HIS" && q.col_dbl(8) != 0))
            throw std::runtime_error("Ambiguous or invalid receptor_pi_pi atom " + spec + ":" + name);
        if (nitrogen) {
            if (type == VN_TYPE_N_D) donor = id;
            else if (residue == "HIS" && type == VN_TYPE_N_A) acceptor = id;
            else throw std::runtime_error("Invalid aromatic nitrogen in " + spec);
        }
    }
    if (atoms.size() != names.size()) throw std::runtime_error("Incomplete receptor_pi_pi site " + spec);
    if (!anchors.insert(atoms.at("CG").id).second)
        throw std::invalid_argument("Duplicate receptor_pi_pi site " + spec);

    std::set<std::pair<int,int>> expected, observed;
    for (const auto& cycle : cycles) {
        for (size_t i=0; i<cycle.size(); ++i) {
            const int a = atoms.at(cycle[i]).id, b = atoms.at(cycle[(i+1)%cycle.size()]).id;
            expected.insert(std::minmax(a,b));
        }
    }
    int donor_h = 0, other_h = 0;
    SqliteStmt edges(db, "SELECT p0,p1 FROM bond");
    while (edges.step()) {
        const int a = read_index(edges,0,"bond.p0"), b = read_index(edges,1,"bond.p1");
        if (ids.count(a) && ids.count(b) && !observed.insert(std::minmax(a,b)).second)
            throw std::runtime_error("Duplicate aromatic bond in " + spec);
        if ((a == donor && hydrogens.count(b)) || (b == donor && hydrogens.count(a))) ++donor_h;
        if ((a == acceptor && hydrogens.count(b)) || (b == acceptor && hydrogens.count(a))) ++other_h;
    }
    if (observed != expected) throw std::runtime_error("Incorrect aromatic connectivity in " + spec);
    if (residue == "HIS" && (std::abs(charge) >= 0.01 || donor < 0 || acceptor < 0 || donor_h != 1 || other_h != 0))
        throw std::runtime_error("Expected a neutral HIS with one ring N-H in " + spec);
    // Broad geometry sanity checks in angstroms, including the fused TRP rings.
    for (const auto& a : atoms) for (const auto& b : atoms) {
        if (a.second.id >= b.second.id) continue;
        double d2 = 0;
        for (int j=0; j<3; ++j) {
            const double diff = a.second.xyz[j] - b.second.xyz[j];
            d2 += diff*diff;
        }
        const bool bonded = observed.count({a.second.id,b.second.id});
        if (bonded ? (d2 <= 1.1*1.1 || d2 >= 1.7*1.7) : (d2 < 1.7*1.7))
            throw std::runtime_error("Invalid aromatic atom spacing in " + spec);
    }
    AromaticSite site{};
    site.geometry = geometry;
    for (const auto& cycle : cycles) site.frames[site.count++] = aromatic_frame(cycle,atoms,spec);
    return site;
}

// Ligand preparation perceives aromaticity. Validate the supplied cycles against
// the enriched graph and atom flags, allowing shared atoms between fused rings.
std::vector<std::vector<RingBiasRow>> read_ligand_rings(sqlite3* db, const UDFlexMolList& ligands) {
    if (!table_exists(db, "ud2_cation_pi_atoms"))
        throw std::runtime_error("Aromatic bias requires the ligand ud2_cation_pi_atoms table");
    std::vector<MolBoundary> bounds;
    if (table_exists(db, "ud2_molecules")) bounds = read_mol_boundaries(db);
    else if (ligands.size() == 1) bounds.push_back({0, "", 0, ligands.front().natom});
    if (bounds.empty() || bounds.size() != ligands.size())
        throw std::runtime_error("Ligand count mismatch loading ud2_cation_pi_atoms");
    std::map<int,size_t> starts;
    for (size_t i=0; i<bounds.size(); ++i) {
        if (bounds[i].natom != ligands[i].natom || !starts.emplace(bounds[i].atom_offset, i).second)
            throw std::runtime_error("Invalid ligand atom ranges loading ud2_cation_pi_atoms");
    }
    int previous_end = 0;
    for (const auto& entry : starts) {
        if (entry.first < previous_end) throw std::runtime_error("Overlapping ligand atom ranges");
        previous_end = entry.first + bounds[entry.second].natom;
    }

    std::vector<std::vector<RingBiasRow>> result(ligands.size());
    SqliteStmt rows(db, "SELECT ring_row,pos,atom_id FROM ud2_cation_pi_atoms ORDER BY ring_row,pos");
    if (!rows.step()) return result;
    // One pass per table, including for an unindexed merged DMS.
    std::set<int> charged;
    SqliteStmt fc(db, "SELECT id FROM particle WHERE formal_charge IS NOT 0");
    while (fc.step()) charged.insert(read_index(fc, 0, "charged particle"));
    if (table_exists(db,"ud2_formal_charges")) {
        SqliteStmt sparse(db, "SELECT atom_id FROM ud2_formal_charges WHERE formal_charge IS NOT 0");
        while (sparse.step()) charged.insert(read_index(sparse, 0, "ud2_formal_charges.atom_id"));
    }
    std::set<std::pair<int,int>> edges;
    SqliteStmt bonds(db, "SELECT p0,p1 FROM bond");
    while (bonds.step()) {
        int a = read_index(bonds, 0, "bond.p0"), b = read_index(bonds, 1, "bond.p1");
        edges.emplace(std::min(a,b), std::max(a,b));
    }
    std::set<std::vector<int>> seen;
    int row = 0;
    bool more = true;
    while (more) {
        const int first = read_index(rows, 2, "ud2_cation_pi_atoms.atom_id");
        auto it = starts.upper_bound(first);
        if (it == starts.begin()) throw std::runtime_error("Orphan ud2_cation_pi_atoms.atom_id");
        const size_t i = std::prev(it)->second;
        const auto& m = ligands[i];
        const int off = bounds[i].atom_offset;
        RingBiasRow ring;
        std::vector<int> ids;
        do {
            const int id = read_index(rows, 2, "ud2_cation_pi_atoms.atom_id");
            const int atom = id - off;
            if (read_index(rows, 0, "ring_row") != row || read_index(rows, 1, "pos") != ring.n ||
                ring.n >= 6 || atom < 0 || atom >= m.natom || charged.count(id) ||
                m.vina_types.at(atom) == VN_TYPE_H || !m.aromatic.at(atom))
                throw std::runtime_error("Invalid ligand aromatic ring " + std::to_string(row));
            ids.push_back(id);
            ring.atoms[ring.n++] = atom;
            more = rows.step();
        } while (more && read_index(rows, 0, "ring_row") == row);
        if (ring.n < 5) throw std::runtime_error("Expected five or six atoms in ligand aromatic ring");
        for (int k=0; k<ring.n; ++k) {
            const int a = ids[k], b = ids[(k+1) % ring.n];
            if (!edges.count({std::min(a,b), std::max(a,b)}))
                throw std::runtime_error("Missing cyclic bond in ligand aromatic ring " + std::to_string(row));
        }
        std::sort(ids.begin(),ids.end());
        if (std::adjacent_find(ids.begin(),ids.end()) != ids.end() || !seen.insert(ids).second)
            throw std::runtime_error("Repeated atom or duplicate ligand aromatic ring");
        result[i].push_back(ring);
        ++row;
    }
    return result;
}

void load_ligand_rings(sqlite3* db, UDFlexMolList& ligands, const char* term, size_t sites, bool maximum) {
    auto rings = read_ligand_rings(db, ligands);
    size_t total = 0, empty = 0;
    for (size_t i=0; i<ligands.size(); ++i) {
        total += rings[i].size();
        if (rings[i].empty()) ++empty;
        ligands[i].cation_rings = std::move(rings[i]);
    }
    spdlog::info("{} sites={} aggregation={} rings={} zero_row_ligands={}",
                 term, sites, maximum ? "max" : "sum", total, empty);
}

} // anonymous namespace

void read_receptor_cation_pi_bias(const std::string& receptor_path, const std::string& ligand_path,
                                  DockParam& params, UDFlexMolList& ligands) {
    if (params.cation_sites.empty() || params.cation_sites.size() > MAX_CATION_SITES)
        throw std::invalid_argument("Invalid receptor_cation_pi site count");
    SqliteDB receptor(receptor_path), ligand(ligand_path);
    std::set<int> anchors;
    std::vector<CationSite> resolved;
    for (const auto& spec : params.cation_sites) {
        const auto site = resolve_cation_site(receptor.db, spec, anchors);
        resolved.push_back(site);
        spdlog::info("receptor_cation_pi cation={} center=({},{},{})",
                     spec, site.xyz[0], site.xyz[1], site.xyz[2]);
    }
    load_ligand_rings(ligand.db, ligands, "receptor_cation_pi", resolved.size(), params.cation_max);
    params.cation_resolved = std::move(resolved);
}

void read_receptor_pi_pi_bias(const std::string& receptor_path, const std::string& ligand_path,
                              DockParam& params, UDFlexMolList& ligands) {
    if (params.aromatic_sites.empty() || params.aromatic_sites.size() > MAX_AROMATIC_SITES)
        throw std::invalid_argument("Invalid receptor_pi_pi site count");
    SqliteDB receptor(receptor_path), ligand(ligand_path);
    std::set<int> anchors;
    std::vector<AromaticSite> resolved;
    for (const auto& spec : params.aromatic_sites) {
        const auto site = resolve_aromatic_site(receptor.db, spec.first, spec.second, anchors);
        resolved.push_back(site);
        for (int i=0; i<site.count; ++i) {
            const auto& f = site.frames[i];
            spdlog::info("receptor_pi_pi aromatic={} ring={} center=({},{},{}) normal=({},{},{})",
                         spec.first, i, f.c[0], f.c[1], f.c[2], f.n[0], f.n[1], f.n[2]);
        }
    }
    load_ligand_rings(ligand.db, ligands, "receptor_pi_pi", resolved.size(), params.aromatic_max);
    params.aromatic_resolved = std::move(resolved);
}

/// Rows of one molecule-keyed table (ud2_root_atoms, ud2_torsions, ...) grouped by molecule_id.
/// The protocol runner writes these tables without a molecule_id index, so a "WHERE molecule_id = k"
/// query per ligand scans the whole table: quadratic in the ligand count (16.6 s of a 2,000-ligand
/// read, 66 s at 4,000). Each table is read once instead, on first use, and a ligand takes its rows
/// from its bucket wherever that provably gives the rows of its per-ligand query; the callers run the
/// per-ligand query otherwise.
template <typename Row>
struct MolBuckets {
    bool loaded = false;
    bool usable = false;   // every non-NULL molecule_id is stored as an INTEGER
    std::unordered_map<sqlite3_int64, std::vector<Row>> rows;
    std::vector<Row> empty;

    /// Rows whose molecule_id equals mol_id, in the order of the bulk query.
    std::vector<Row>& of(int mol_id) {
        auto it = rows.find(mol_id);
        return it == rows.end() ? empty : it->second;
    }
};

/// Run `sql` (column 0 = molecule_id) once and fill the buckets with fill(q). A molecule_id stored as an
/// INTEGER equals the integer literal k of "WHERE molecule_id = k" exactly when its value is k, whatever the
/// column affinity, and NULL never does; any other storage class (or a failed step) leaves the buckets unusable.
template <typename Row, typename Fill>
static void load_mol_buckets(sqlite3* db, const std::string& sql, MolBuckets<Row>& b, Fill fill) {
    b.loaded = true;
    SqliteStmt q(db, sql);
    int rc;
    while ((rc = sqlite3_step(q.stmt)) == SQLITE_ROW) {
        int type = sqlite3_column_type(q.stmt, 0);
        if (type == SQLITE_NULL) continue;
        if (type != SQLITE_INTEGER) break;
        b.rows[sqlite3_column_int64(q.stmt, 0)].push_back(fill(q));
    }
    b.usable = rc == SQLITE_DONE;
    if (!b.usable) b.rows.clear();
}

/// The rows of a per-ligand query, in its order.
template <typename Row, typename Fill>
static std::vector<Row> query_rows(sqlite3* db, const std::string& sql, Fill fill) {
    std::vector<Row> rows;
    SqliteStmt q(db, sql);
    while (q.step()) rows.push_back(fill(q));
    return rows;
}

/// Whether a table has any index (including the automatic ones of PRIMARY KEY / UNIQUE). Without one, a
/// query on it with no ORDER BY can only scan it, so its rows come in rowid order.
static bool table_has_index(sqlite3* db, const char* table_name) {
    SqliteStmt q(db, std::string("PRAGMA index_list(") + table_name + ")");
    return q.step();
}


void read_multi_ligand_dms_full(const std::string& dms_path,
                                UDFlexMolList& out_flex_list,
                                std::vector<FFMinData>& out_ff_list,
                                std::vector<SDFMolData>& out_sdf_list,
                                const AtomTypeProps& type_props,
                                bool use_tor_lib) {
    spdlog::info("Reading multi-ligand merged DMS: {}", dms_path);
    SqliteDB db(dms_path);

    auto boundaries = read_mol_boundaries(db.db);
    spdlog::info("  Found {} ligands in merged DMS", boundaries.size());
    const bool has_ff_tables = table_exists(db.db, "nonbonded_param");
    int n_ff_unpopulated = 0;  // ligands with FF tables but not every atom parameterised
    const size_t first_ligand = out_flex_list.size();  // the ligands this read appends start here
    check_registered_tables(db.db, true, nullptr, 0);

    // Molecule-keyed tables, each read once (see MolBuckets). A row keeps the column values exactly as
    // the per-ligand loop reads them (same sqlite3_column_* call on the same stored value).
    struct AtomRow { int id, vina_type; Real x, y, z, charge; };
    std::unordered_map<int, std::vector<AtomRow>> atoms;
    for (const auto& mb : boundaries) atoms.try_emplace(mb.molecule_id);
    read_typed_atoms(db.db, type_props, AtomSource::merged, [&](SqliteStmt& q, int id, int type, int mol_id) {
        auto bucket = atoms.find(mol_id);
        if (bucket == atoms.end())
            throw std::runtime_error(fmt::format("Unknown molecule {} in ud2_atom_props for atom {}", mol_id, id));
        bucket->second.push_back({id, type, static_cast<Real>(q.col_dbl(1)), static_cast<Real>(q.col_dbl(2)),
                                  static_cast<Real>(q.col_dbl(3)), static_cast<Real>(q.col_dbl(4))});
    });
    for (const auto& mb : boundaries) {
        const auto& rows = atoms.at(mb.molecule_id);
        if (rows.size() != static_cast<size_t>(mb.natom))
            throw std::runtime_error(fmt::format("Incomplete ligand ud2_atom_props for molecule {}", mb.molecule_id));
        for (int i = 0; i < mb.natom; ++i) {
            if (rows[i].id != mb.atom_offset + i)
                throw std::runtime_error(fmt::format("Misaligned ud2_atom_props for molecule {} at atom {}",
                                                     mb.molecule_id, rows[i].id));
        }
    }
    struct TorsionRow {
        sqlite3_int64 key; bool key_int; int tor_id; int atoms[4]; double dihedral;
        bool mobile_null; std::string mobile;
    };
    struct RangeRow { int tid_type; sqlite3_int64 tid; double lo, hi; };
    struct ChargeRow { int atom_id, formal_charge; };
    struct StereoRow { int p0, p1, stereo; };
    struct PropRow { bool both; std::string key, value; };
    MolBuckets<int> root_buckets;
    MolBuckets<TorsionRow> torsion_buckets;
    MolBuckets<RangeRow> range_buckets;
    MolBuckets<ChargeRow> charge_buckets;
    MolBuckets<StereoRow> stereo_buckets;
    MolBuckets<PropRow> prop_buckets;
    bool props_scan_order = false;   // ud2_sdf_properties has no index: per-ligand rows come in rowid order
    auto torsion_row = [](SqliteStmt& q, int c) {
        TorsionRow r;
        r.key_int = sqlite3_column_type(q.stmt, c) == SQLITE_INTEGER;
        r.key = sqlite3_column_int64(q.stmt, c);
        r.tor_id = q.col_int(c);
        for (int k = 0; k < 4; k++) r.atoms[k] = q.col_int(c + 1 + k);
        r.dihedral = q.col_dbl(c + 5);
        const char* text = reinterpret_cast<const char*>(sqlite3_column_text(q.stmt, c + 6));
        r.mobile_null = text == nullptr;
        if (text) r.mobile = text;
        return r;
    };
    auto charge_row = [](SqliteStmt& q, int c) { return ChargeRow{q.col_int(c), q.col_int(c + 1)}; };
    auto stereo_row = [](SqliteStmt& q, int c) { return StereoRow{q.col_int(c), q.col_int(c + 1), q.col_int(c + 2)}; };
    auto prop_row = [](SqliteStmt& q, int c) {
        const char* k = reinterpret_cast<const char*>(sqlite3_column_text(q.stmt, c));
        const char* v = reinterpret_cast<const char*>(sqlite3_column_text(q.stmt, c + 1));
        PropRow r;
        r.both = k && v;
        if (r.both) { r.key = k; r.value = v; }
        return r;
    };

    for (const auto& mb : boundaries) {
        int off = mb.atom_offset;
        int na = mb.natom;
        int mol_id = mb.molecule_id;

        UDFlexMol flex;
        FFMinData ff;
        SDFMolData sdf;

        // --- 1. Per-atom data (coords, types) ---
        {
            Real coords_sum[3] = {0};
            for (const auto& r : atoms.at(mol_id)) {
                flex.coords.push_back(r.x);
                flex.coords.push_back(r.y);
                flex.coords.push_back(r.z);
                flex.vina_types.push_back(r.vina_type);
                flex.charges.push_back(r.charge);
                coords_sum[0] += r.x;
                coords_sum[1] += r.y;
                coords_sum[2] += r.z;
            }
            flex.natom = static_cast<int>(flex.charges.size());
            if (flex.natom > 0) {
                flex.center[0] = coords_sum[0] / flex.natom;
                flex.center[1] = coords_sum[1] / flex.natom;
                flex.center[2] = coords_sum[2] / flex.natom;
            }
        }

        // Molecule name: prefer original_name (input SDF _Name),
        // fall back to molecule_name, then ud2_molecules.mol_name
        flex.name = mb.mol_name;
        if (table_exists(db.db, "ud2_metadata")) {
            // Try original_name first
            std::string sql_orig =
                "SELECT value FROM ud2_metadata WHERE molecule_id = " +
                std::to_string(mol_id) + " AND key = 'original_name'";
            SqliteStmt qo(db.db, sql_orig);
            if (qo.step()) {
                const char* val = reinterpret_cast<const char*>(
                    sqlite3_column_text(qo.stmt, 0));
                if (val && val[0]) flex.name = val;
            }
            // Fall back to molecule_name if original_name was empty
            if (flex.name == mb.mol_name) {
                std::string sql =
                    "SELECT value FROM ud2_metadata WHERE molecule_id = " +
                    std::to_string(mol_id) + " AND key = 'molecule_name'";
                SqliteStmt qm(db.db, sql);
                if (qm.step()) {
                    const char* val = reinterpret_cast<const char*>(
                        sqlite3_column_text(qm.stmt, 0));
                    if (val) flex.name = val;
                }
            }
        }

        spdlog::info("  Ligand {} ({}): {} atoms, offset {}",
                      mol_id, flex.name, flex.natom, off);

        // --- 2. Read 1-4 pairs (from pair_12_6_es_term, absent when no FF) ---
        if (table_exists(db.db, "pair_12_6_es_term")) {
            std::string sql =
                "SELECT p0, p1 FROM pair_12_6_es_term "
                "WHERE p0 >= " + std::to_string(off) +
                " AND p0 < " + std::to_string(off + na) +
                " AND p1 >= " + std::to_string(off) +
                " AND p1 < " + std::to_string(off + na);
            SqliteStmt q(db.db, sql);
            while (q.step()) {
                int i = q.col_int(0) - off;  // rebase to 0
                int j = q.col_int(1) - off;
                flex.pairs_14.insert(std::make_pair(std::min(i,j), std::max(i,j)));
            }
        }

        // --- 3. Exclusions (1-2 & 1-3) ---
        if (table_exists(db.db, "exclusion")) {
            std::string sql =
                "SELECT p0, p1 FROM exclusion "
                "WHERE p0 >= " + std::to_string(off) +
                " AND p0 < " + std::to_string(off + na) +
                " AND p1 >= " + std::to_string(off) +
                " AND p1 < " + std::to_string(off + na);
            SqliteStmt q(db.db, sql);
            while (q.step()) {
                int i = q.col_int(0) - off;
                int j = q.col_int(1) - off;
                auto p = std::make_pair(std::min(i,j), std::max(i,j));
                if (flex.pairs_14.find(p) == flex.pairs_14.end()) {
                    flex.pairs_1213.insert(p);
                }
            }
        }
        if (flex.pairs_1213.empty() && flex.pairs_14.empty()) {
            derive_bond_path_exclusions(db.db, off, na, flex.pairs_1213, flex.pairs_14);
        }
        ligand_charge_annotations(db.db, off, na, flex.vina_types, type_props, flex.charges,
                                  flex.charges_ua, flex.charged_group, &flex.polar_env_class);
        read_ligand_scoring_annotations(db.db, off, na, flex.aromatic, flex.torsion_penalties);

        // --- 4. Root atoms ---
        std::set<int> root_atoms;
        {
            if (!root_buckets.loaded) {
                load_mol_buckets(db.db, "SELECT molecule_id, atom_id FROM ud2_root_atoms",
                                 root_buckets, [](SqliteStmt& q) { return q.col_int(1); });
            }
            // a set: the row order does not matter
            std::vector<int> rows;
            if (root_buckets.usable) {
                rows = root_buckets.of(mol_id);
            } else {
                std::string sql =
                    "SELECT atom_id FROM ud2_root_atoms "
                    "WHERE molecule_id = " + std::to_string(mol_id);
                rows = query_rows<int>(db.db, sql, [](SqliteStmt& q) { return q.col_int(0); });
            }
            for (int atom_id : rows) {
                root_atoms.insert(atom_id - off);  // rebase
            }
        }

        // --- 5. Torsions ---
        {
            if (!torsion_buckets.loaded) {
                load_mol_buckets(db.db,
                    "SELECT molecule_id, torsion_id, atom_i, atom_j, atom_k, atom_l, "
                    "       dihedral_value, mobile_atoms "
                    "FROM ud2_torsions",
                    torsion_buckets, [&](SqliteStmt& q) { return torsion_row(q, 1); });
            }
            // ORDER BY torsion_id: the sorted bucket is that order when the ids are distinct integers
            std::vector<TorsionRow> rows;
            bool from_bucket = torsion_buckets.usable;
            if (from_bucket) {
                rows = torsion_buckets.of(mol_id);
                for (const auto& r : rows) from_bucket = from_bucket && r.key_int;
            }
            if (from_bucket) {
                std::sort(rows.begin(), rows.end(),
                          [](const TorsionRow& a, const TorsionRow& b) { return a.key < b.key; });
                for (size_t i = 1; i < rows.size(); i++) from_bucket = from_bucket && rows[i - 1].key < rows[i].key;
            }
            if (!from_bucket) {
                std::string sql =
                    "SELECT torsion_id, atom_i, atom_j, atom_k, atom_l, "
                    "       dihedral_value, mobile_atoms "
                    "FROM ud2_torsions WHERE molecule_id = " + std::to_string(mol_id) +
                    " ORDER BY torsion_id";
                rows = query_rows<TorsionRow>(db.db, sql, [&](SqliteStmt& q) { return torsion_row(q, 0); });
            }

            for (const auto& r : rows) {
                int tor_id = r.tor_id;
                UDTorsion torsion;
                torsion.atoms[0] = r.atoms[0] - off;
                torsion.atoms[1] = r.atoms[1] - off;
                torsion.atoms[2] = r.atoms[2] - off;
                torsion.atoms[3] = r.atoms[3] - off;
                torsion.axis[0] = torsion.atoms[1];
                torsion.axis[1] = torsion.atoms[2];

                Real dihedral_deg = static_cast<Real>(r.dihedral);
                flex.dihedrals.push_back(dihedral_deg * static_cast<Real>(M_PI / 180.0));

                // Parse mobile atoms from CSV text and rebase
                const char* mobile_text = r.mobile_null ? nullptr : r.mobile.c_str();
                auto mobile = parse_csv_ints(mobile_text);
                for (auto& a : mobile) a -= off;
                torsion.rotated_atoms = std::move(mobile);

                // Read torsion ranges
                if (use_tor_lib && table_exists(db.db, "ud2_torsion_ranges")) {
                    if (!range_buckets.loaded) {
                        load_mol_buckets(db.db,
                            "SELECT molecule_id, torsion_id, range_lo, range_hi "
                            "FROM ud2_torsion_ranges ORDER BY rowid",
                            range_buckets, [](SqliteStmt& q) {
                                return RangeRow{sqlite3_column_type(q.stmt, 1), sqlite3_column_int64(q.stmt, 1),
                                                q.col_dbl(2), q.col_dbl(3)};
                            });
                    }
                    // WHERE torsion_id = tor_id ... ORDER BY rowid: the bucket rows with that integer
                    // torsion_id, in rowid order, unless a row of this molecule stores another kind of value
                    std::vector<RangeRow> range_rows;
                    bool ranges_from_bucket = range_buckets.usable;
                    if (ranges_from_bucket) {
                        for (const auto& rr : range_buckets.of(mol_id)) {
                            if (rr.tid_type != SQLITE_INTEGER && rr.tid_type != SQLITE_NULL) ranges_from_bucket = false;
                            if (rr.tid_type == SQLITE_INTEGER && rr.tid == tor_id) range_rows.push_back(rr);
                        }
                    }
                    if (!ranges_from_bucket) {
                        std::string sql_r =
                            "SELECT range_lo, range_hi FROM ud2_torsion_ranges "
                            "WHERE torsion_id = " + std::to_string(tor_id) +
                            " AND molecule_id = " + std::to_string(mol_id) +
                            " ORDER BY rowid";
                        range_rows = query_rows<RangeRow>(db.db, sql_r, [](SqliteStmt& q) {
                            return RangeRow{SQLITE_NULL, 0, q.col_dbl(0), q.col_dbl(1)};
                        });
                    }
                    for (const auto& rr : range_rows) {
                        Real lo = static_cast<Real>(rr.lo * M_PI / 180.0);
                        Real hi = static_cast<Real>(rr.hi * M_PI / 180.0);
                        if (lo < hi) {
                            torsion.range_list.push_back(lo);
                            torsion.range_list.push_back(hi);
                        } else if (lo > 0 && hi < 0) {
                            torsion.range_list.push_back(lo);
                            torsion.range_list.push_back(static_cast<Real>(M_PI));
                            torsion.range_list.push_back(static_cast<Real>(-M_PI));
                            torsion.range_list.push_back(hi);
                        } else {
                            spdlog::critical("DMS torsion range error: lo={}, hi={}", lo, hi);
                        }
                    }
                }
                if (torsion.range_list.empty()) {
                    torsion.range_list.push_back(static_cast<Real>(-M_PI));
                    torsion.range_list.push_back(static_cast<Real>(M_PI));
                }

                flex.torsions.push_back(torsion);
            }
        }
        spdlog::info("    Torsions: {}", flex.torsions.size());

        // --- 6. Compute fragments, then intra_pairs ---
        {
            std::vector<std::set<int>> frags;
            split_torsions_into_frags(root_atoms, flex.torsions, frags);

            for (int i = 0; i < flex.natom; i++) {
                if (type_props.is_hydrogen[flex.vina_types[i]]) continue;  // zero energy, dead weight
                for (int j = i + 1; j < flex.natom; j++) {
                    if (type_props.is_hydrogen[flex.vina_types[j]]) continue;
                    auto p = std::make_pair(i, j);
                    if (flex.pairs_1213.find(p) == flex.pairs_1213.end() &&
                        flex.pairs_14.find(p) == flex.pairs_14.end() &&
                        !checkInAnySameSet(frags, i, j)) {
                        flex.intra_pairs.push_back(i);
                        flex.intra_pairs.push_back(j);
                    }
                }
            }
        }
        spdlog::info("    Intra pairs: {}", flex.intra_pairs.size() / 2);
        const int n_ff_only = split_ff_only_torsions(flex, type_props);
        if (n_ff_only > 0) {
            spdlog::info("    {} hydrogen-only torsions removed from the search (kept for FF minimisation)", n_ff_only);
        }

        // --- 7. Read FF params for this molecule (skip when FF tables absent) ---
        if (has_ff_tables) {
            const TableScope scope{off, na, true};
            read_atom_params(db.db, ff.lig_atoms, scope);
            if (na <= 0 || ff.lig_atoms.natom != na) {
                ++n_ff_unpopulated;
                ff = FFMinData();
            } else {
                const auto error = read_ligand_terms(db.db, scope, ff);
                if (!error.empty()) {
                    spdlog::warn("  Ligand {} ({}): {}; FF scoring disabled for this ligand",
                                 mol_id, flex.name, error);
                    ff = FFMinData();
                }
            }
        }
        spdlog::info("    FF: {} atoms, {} 1-4 pairs, {} torsions, {} excl, {} bonds, {} angles",
                      ff.lig_atoms.natom, ff.lig_pairs_14.size(),
                      ff.lig_torsions.size(), ff.lig_exclusions.size(),
                      ff.lig_bonds.size(), ff.lig_angles.size());

        // --- 8. Extension tables (register_table_reader: ud2_bias in ext/bias/bias_reader.cpp, ud2_ring_bias in
        //        ext/bias/ring_reader.cpp), when present ---
        read_registered_tables(db.db, TableScope{off, na, true}, flex);

        // --- 9. SDF output data ---
        // Atomic numbers
        {
            std::string sql =
                "SELECT id, anum FROM particle "
                "WHERE id >= " + std::to_string(off) +
                " AND id < " + std::to_string(off + na) +
                " ORDER BY id";
            SqliteStmt q(db.db, sql);
            while (q.step()) {
                sdf.anum.push_back(q.col_int(1));
            }
            sdf.natom = static_cast<int>(sdf.anum.size());
        }
        sdf.formal_charge.assign(sdf.natom, 0);

        // Bonds (rebased)
        {
            std::string sql =
                "SELECT p0, p1, [order] FROM bond "
                "WHERE p0 >= " + std::to_string(off) +
                " AND p0 < " + std::to_string(off + na) +
                " AND p1 >= " + std::to_string(off) +
                " AND p1 < " + std::to_string(off + na);
            SqliteStmt q(db.db, sql);
            while (q.step()) {
                SDFBond b;
                b.p0 = q.col_int(0) - off;
                b.p1 = q.col_int(1) - off;
                b.order = q.col_int(2);
                b.stereo = 0;
                sdf.bonds.push_back(b);
            }
        }

        // Formal charges
        if (table_exists(db.db, "ud2_formal_charges")) {
            if (!charge_buckets.loaded) {
                load_mol_buckets(db.db, "SELECT molecule_id, atom_id, formal_charge FROM ud2_formal_charges",
                                 charge_buckets, [&](SqliteStmt& q) { return charge_row(q, 1); });
            }
            // the last row of an atom wins: the row order does not matter when the atom ids are distinct
            std::vector<ChargeRow> rows;
            bool from_bucket = charge_buckets.usable;
            if (from_bucket) {
                rows = charge_buckets.of(mol_id);
                std::vector<int> ids;
                for (const auto& r : rows) ids.push_back(r.atom_id);
                std::sort(ids.begin(), ids.end());
                from_bucket = std::adjacent_find(ids.begin(), ids.end()) == ids.end();
            }
            if (!from_bucket) {
                std::string sql =
                    "SELECT atom_id, formal_charge FROM ud2_formal_charges "
                    "WHERE molecule_id = " + std::to_string(mol_id);
                rows = query_rows<ChargeRow>(db.db, sql, [&](SqliteStmt& q) { return charge_row(q, 0); });
            }
            for (const auto& r : rows) {
                int aid = r.atom_id - off;
                int fc  = r.formal_charge;
                if (aid >= 0 && aid < sdf.natom) {
                    sdf.formal_charge[aid] = fc;
                }
            }
        }

        // Bond stereo (rebased)
        if (table_exists(db.db, "ud2_bond_stereo")) {
            if (!stereo_buckets.loaded) {
                load_mol_buckets(db.db, "SELECT molecule_id, bond_p0, bond_p1, stereo FROM ud2_bond_stereo",
                                 stereo_buckets, [&](SqliteStmt& q) { return stereo_row(q, 1); });
            }
            // the last row of a bond wins: the row order does not matter when the bonds are distinct
            std::vector<StereoRow> rows;
            bool from_bucket = stereo_buckets.usable;
            if (from_bucket) {
                rows = stereo_buckets.of(mol_id);
                std::vector<std::pair<int, int>> bonds;
                for (const auto& r : rows) bonds.emplace_back(r.p0, r.p1);
                std::sort(bonds.begin(), bonds.end());
                from_bucket = std::adjacent_find(bonds.begin(), bonds.end()) == bonds.end();
            }
            if (!from_bucket) {
                std::string sql =
                    "SELECT bond_p0, bond_p1, stereo FROM ud2_bond_stereo "
                    "WHERE molecule_id = " + std::to_string(mol_id);
                rows = query_rows<StereoRow>(db.db, sql, [&](SqliteStmt& q) { return stereo_row(q, 0); });
            }
            for (const auto& r : rows) {
                int p0 = r.p0 - off;
                int p1 = r.p1 - off;
                int st = r.stereo;
                for (auto& b : sdf.bonds) {
                    if (b.p0 == p0 && b.p1 == p1) {
                        b.stereo = st;
                        break;
                    }
                }
            }
        }

        // User SDF properties
        if (table_exists(db.db, "ud2_sdf_properties")) {
            if (!prop_buckets.loaded) {
                props_scan_order = !table_has_index(db.db, "ud2_sdf_properties");
                load_mol_buckets(db.db, "SELECT molecule_id, key, value FROM ud2_sdf_properties",
                                 prop_buckets, [&](SqliteStmt& q) { return prop_row(q, 1); });
            }
            // no ORDER BY: without an index both queries can only scan the table, so both return rowid
            // order; with one, the bucket stands in only for a ligand with at most one row
            std::vector<PropRow> rows;
            bool from_bucket = prop_buckets.usable;
            if (from_bucket) {
                rows = prop_buckets.of(mol_id);
                from_bucket = props_scan_order || rows.size() <= 1;
            }
            if (!from_bucket) {
                std::string sql =
                    "SELECT key, value FROM ud2_sdf_properties "
                    "WHERE molecule_id = " + std::to_string(mol_id);
                rows = query_rows<PropRow>(db.db, sql, [&](SqliteStmt& q) { return prop_row(q, 0); });
            }
            for (const auto& r : rows) {
                if (r.both) {
                    sdf.properties.push_back({r.key, r.value});
                }
            }
        }

        // Molecule name for SDF output: prefer original_name
        if (table_exists(db.db, "ud2_metadata")) {
            std::string sql1 =
                "SELECT value FROM ud2_metadata "
                "WHERE molecule_id = " + std::to_string(mol_id) +
                " AND key = 'original_name'";
            SqliteStmt q1(db.db, sql1);
            if (q1.step()) {
                const char* val = reinterpret_cast<const char*>(
                    sqlite3_column_text(q1.stmt, 0));
                if (val) sdf.mol_name = val;
            }
            if (sdf.mol_name.empty()) {
                std::string sql2 =
                    "SELECT value FROM ud2_metadata "
                    "WHERE molecule_id = " + std::to_string(mol_id) +
                    " AND key = 'molecule_name'";
                SqliteStmt q2(db.db, sql2);
                if (q2.step()) {
                    const char* val = reinterpret_cast<const char*>(
                        sqlite3_column_text(q2.stmt, 0));
                    if (val) sdf.mol_name = val;
                }
            }
        }

        sdf.loaded = true;

        out_flex_list.push_back(std::move(flex));
        out_ff_list.push_back(std::move(ff));
        out_sdf_list.push_back(std::move(sdf));
    }
    check_registered_tables(db.db, false, out_flex_list.data() + first_ligand, out_flex_list.size() - first_ligand);

    if (n_ff_unpopulated > 0) {
        spdlog::warn("  {} of {} ligands have FF tables without nonbonded parameters for every atom; "
                     "FF scoring disabled for them", n_ff_unpopulated, boundaries.size());
    }
    spdlog::info("Multi-ligand DMS loaded: {} ligands", boundaries.size());
}


// ===================== SDF output data reader =====================

void read_sdf_mol_data(const std::string& dms_path, SDFMolData& out) {
    spdlog::info("Reading SDF mol data from DMS: {}", dms_path);
    SqliteDB db(dms_path);

    // Check for sdf_natom in ud2_metadata (PROTAC: write only first N atoms)
    int sdf_natom = -1;  // -1 = no limit, use all atoms
    if (table_exists(db.db, "ud2_metadata")) {
        SqliteStmt q(db.db, "SELECT value FROM ud2_metadata WHERE key = 'sdf_natom'");
        if (q.step()) {
            const char* val = reinterpret_cast<const char*>(
                sqlite3_column_text(q.stmt, 0));
            if (val) sdf_natom = std::atoi(val);
        }
    }
    if (sdf_natom > 0) {
        spdlog::info("  sdf_natom={} (filtering to first {} atoms)", sdf_natom, sdf_natom);
    }

    // 1. Atomic numbers from particle table
    {
        std::string sql = (sdf_natom > 0)
            ? "SELECT id, anum FROM particle WHERE id < " + std::to_string(sdf_natom) + " ORDER BY id"
            : "SELECT id, anum FROM particle ORDER BY id";
        SqliteStmt q(db.db, sql);
        while (q.step()) {
            out.anum.push_back(q.col_int(1));
        }
        out.natom = static_cast<int>(out.anum.size());
    }
    spdlog::info("  SDF atoms: {}", out.natom);

    // Initialise formal charges to zero
    out.formal_charge.assign(out.natom, 0);

    // 2. Bond table (p0, p1, order)
    {
        std::string sql = (sdf_natom > 0)
            ? "SELECT p0, p1, [order] FROM bond WHERE p0 < "
              + std::to_string(sdf_natom) + " AND p1 < " + std::to_string(sdf_natom)
            : "SELECT p0, p1, [order] FROM bond";
        SqliteStmt q(db.db, sql);
        while (q.step()) {
            SDFBond b;
            b.p0 = q.col_int(0);
            b.p1 = q.col_int(1);
            b.order = q.col_int(2);
            b.stereo = 0;
            out.bonds.push_back(b);
        }
    }
    spdlog::info("  SDF bonds: {}", out.bonds.size());

    // 3. Formal charges from ud2_formal_charges (sparse, only non-zero)
    if (table_exists(db.db, "ud2_formal_charges")) {
        SqliteStmt q(db.db, "SELECT atom_id, formal_charge FROM ud2_formal_charges");
        while (q.step()) {
            int aid = q.col_int(0);
            int fc  = q.col_int(1);
            if (aid >= 0 && aid < out.natom) {
                out.formal_charge[aid] = fc;
            }
        }
    }

    // 4. Bond stereo from ud2_bond_stereo (sparse, only non-zero)
    if (table_exists(db.db, "ud2_bond_stereo")) {
        SqliteStmt q(db.db, "SELECT bond_p0, bond_p1, stereo FROM ud2_bond_stereo");
        while (q.step()) {
            int p0 = q.col_int(0);
            int p1 = q.col_int(1);
            int st = q.col_int(2);
            // Find the matching bond and set its stereo
            for (auto& b : out.bonds) {
                if (b.p0 == p0 && b.p1 == p1) {
                    b.stereo = st;
                    break;
                }
            }
        }
    }

    // 5. User SDF properties from ud2_sdf_properties
    if (table_exists(db.db, "ud2_sdf_properties")) {
        SqliteStmt q(db.db, "SELECT key, value FROM ud2_sdf_properties");
        while (q.step()) {
            const char* k = reinterpret_cast<const char*>(
                sqlite3_column_text(q.stmt, 0));
            const char* v = reinterpret_cast<const char*>(
                sqlite3_column_text(q.stmt, 1));
            if (k && v) {
                out.properties.push_back({std::string(k), std::string(v)});
            }
        }
    }

    // 6. Molecule name: prefer original_name (from input SDF _Name),
    //    fall back to molecule_name (internal MOL_0)
    if (table_exists(db.db, "ud2_metadata")) {
        SqliteStmt q1(db.db, "SELECT value FROM ud2_metadata WHERE key = 'original_name'");
        if (q1.step()) {
            const char* val = reinterpret_cast<const char*>(
                sqlite3_column_text(q1.stmt, 0));
            if (val) out.mol_name = val;
        }
        if (out.mol_name.empty()) {
            SqliteStmt q2(db.db, "SELECT value FROM ud2_metadata WHERE key = 'molecule_name'");
            if (q2.step()) {
                const char* val = reinterpret_cast<const char*>(
                    sqlite3_column_text(q2.stmt, 0));
                if (val) out.mol_name = val;
            }
        }
    }

    out.loaded = true;
    spdlog::info("  SDF mol data loaded: {} atoms, {} bonds, {} properties",
                 out.natom, out.bonds.size(), out.properties.size());
}

std::vector<std::vector<std::vector<Real>>> read_selected_poses(
    const std::string& path, const std::vector<std::string>& names) {
    SqliteDB db(path);
    SqliteStmt query(db.db, "SELECT rank, xyz FROM selected_poses WHERE name = ? ORDER BY rank");
    std::vector<std::vector<std::vector<Real>>> result(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        sqlite3_bind_text(query.stmt, 1, names[i].c_str(), -1, SQLITE_TRANSIENT);
        int rc;
        while ((rc = sqlite3_step(query.stmt)) == SQLITE_ROW) {
            if (query.col_int(0) != static_cast<int>(result[i].size()))
                throw std::runtime_error("Nonconsecutive selected pose ranks for " + names[i]);
            std::istringstream input(query.col_str(1));
            std::vector<Real> xyz;
            Real x;
            while (input >> x) xyz.push_back(x);
            if (!input.eof()) throw std::runtime_error("Invalid selected coordinates for " + names[i]);
            result[i].push_back(std::move(xyz));
        }
        if (rc != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(db.db));
        sqlite3_reset(query.stmt);
    }
    return result;
}
