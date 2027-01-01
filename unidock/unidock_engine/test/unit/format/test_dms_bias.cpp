//
// Unit tests for reading ud2_bias table from enriched DMS files.
//

#include <catch2/catch_amalgamated.hpp>
#include "format/dms_reader.h"
#include "model/model.h"
#include "constants/constants.h"
#include "score/terms.h"

#include <sqlite3.h>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

static const std::string DMS_TEST_DIR = std::string(TEST_DATA_DIR) + "ff_minimize/tyk2/";

// Helper: copy a file (binary safe)
static bool copy_file(const std::string& src, const std::string& dst) {
    std::ifstream  in(src,  std::ios::binary);
    std::ofstream out(dst, std::ios::binary);
    if (!in || !out) return false;
    out << in.rdbuf();
    return true;
}

// Helper: inject a ud2_bias table with known data into a DMS file
static void inject_bias_table(const std::string& dms_path,
                              const std::vector<int>& atom_ids,
                              const std::vector<float>& ref_x,
                              const std::vector<float>& ref_y,
                              const std::vector<float>& ref_z,
                              const std::vector<float>& v_set,
                              const std::vector<float>& r_param) {
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open(dms_path.c_str(), &db) == SQLITE_OK);

    char* errmsg = nullptr;
    REQUIRE(sqlite3_exec(db, "DROP TABLE IF EXISTS ud2_bias", nullptr, nullptr, &errmsg) == SQLITE_OK);
    REQUIRE(sqlite3_exec(db,
        "CREATE TABLE ud2_bias ("
        "atom_id INTEGER, ref_x REAL, ref_y REAL, ref_z REAL, "
        "v_set REAL, r REAL)",
        nullptr, nullptr, &errmsg) == SQLITE_OK);

    sqlite3_stmt* stmt = nullptr;
    REQUIRE(sqlite3_prepare_v2(db,
        "INSERT INTO ud2_bias VALUES (?, ?, ?, ?, ?, ?)",
        -1, &stmt, nullptr) == SQLITE_OK);

    for (size_t i = 0; i < atom_ids.size(); i++) {
        sqlite3_bind_int(stmt,    1, atom_ids[i]);
        sqlite3_bind_double(stmt, 2, ref_x[i]);
        sqlite3_bind_double(stmt, 3, ref_y[i]);
        sqlite3_bind_double(stmt, 4, ref_z[i]);
        sqlite3_bind_double(stmt, 5, v_set[i]);
        sqlite3_bind_double(stmt, 6, r_param[i]);
        REQUIRE(sqlite3_step(stmt) == SQLITE_DONE);
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
}


TEST_CASE("read_ligand_dms_full reads ud2_bias table", "[dms_bias]") {
    std::string src_path = DMS_TEST_DIR + "ligand_ejm42_enriched.dms";
    std::string tmp_path = "test_bias_tmp.dms";

    REQUIRE(copy_file(src_path, tmp_path));

    // Inject 3 bias entries: atoms 0, 0, 2
    std::vector<int>   ids   = {0,    0,    2};
    std::vector<float> rx    = {1.0f, 2.0f, 3.0f};
    std::vector<float> ry    = {4.0f, 5.0f, 6.0f};
    std::vector<float> rz    = {7.0f, 8.0f, 9.0f};
    std::vector<float> vs    = {0.5f, 0.3f, 0.8f};
    std::vector<float> rp    = {0.0f, 0.0f, 0.0f};

    inject_bias_table(tmp_path, ids, rx, ry, rz, vs, rp);

    UDFlexMol flex;
    FFMinData ff;
    AtomTypeProps type_props;
    init_default_atom_type_props(type_props);

    REQUIRE_NOTHROW(read_ligand_dms_full(tmp_path, flex, ff, type_props, false));

    SECTION("bias entries loaded") {
        REQUIRE(flex.bias.rows.size() == 3);
    }

    SECTION("bias atom indices correct") {
        REQUIRE(flex.bias.rows[0].i == 0);
        REQUIRE(flex.bias.rows[1].i == 0);
        REQUIRE(flex.bias.rows[2].i == 2);
    }

    SECTION("bias params correct") {
        // First entry
        REQUIRE(flex.bias.rows[0].param[0] == Catch::Approx(1.0f));
        REQUIRE(flex.bias.rows[0].param[1] == Catch::Approx(4.0f));
        REQUIRE(flex.bias.rows[0].param[2] == Catch::Approx(7.0f));
        REQUIRE(flex.bias.rows[0].param[3] == Catch::Approx(0.5f));
        REQUIRE(flex.bias.rows[0].param[4] == Catch::Approx(0.0f));

        // Third entry
        REQUIRE(flex.bias.rows[2].param[0] == Catch::Approx(3.0f));
        REQUIRE(flex.bias.rows[2].param[1] == Catch::Approx(6.0f));
        REQUIRE(flex.bias.rows[2].param[2] == Catch::Approx(9.0f));
        REQUIRE(flex.bias.rows[2].param[3] == Catch::Approx(0.8f));
    }

    // Clean up
    std::remove(tmp_path.c_str());
}


TEST_CASE("read_ligand_dms_full without ud2_bias table", "[dms_bias]") {
    // The original enriched DMS has no ud2_bias table — biases should be empty
    std::string path = DMS_TEST_DIR + "ligand_ejm42_enriched.dms";

    UDFlexMol flex;
    FFMinData ff;
    AtomTypeProps type_props;
    init_default_atom_type_props(type_props);

    REQUIRE_NOTHROW(read_ligand_dms_full(path, flex, ff, type_props, false));

    REQUIRE(flex.bias.rows.empty());
    // Other data should still be present
    REQUIRE(flex.natom == 35);
}


TEST_CASE("read_ligand_dms_full with empty ud2_bias table", "[dms_bias]") {
    std::string src_path = DMS_TEST_DIR + "ligand_ejm42_enriched.dms";
    std::string tmp_path = "test_bias_empty_tmp.dms";

    REQUIRE(copy_file(src_path, tmp_path));

    // Create empty ud2_bias table
    inject_bias_table(tmp_path, {}, {}, {}, {}, {}, {});

    UDFlexMol flex;
    FFMinData ff;
    AtomTypeProps type_props;
    init_default_atom_type_props(type_props);

    REQUIRE_NOTHROW(read_ligand_dms_full(tmp_path, flex, ff, type_props, false));

    REQUIRE(flex.bias.rows.empty());
    // Other data should still be present
    REQUIRE(flex.natom == 35);

    std::remove(tmp_path.c_str());
}


TEST_CASE("read_ligand_dms_full many bias entries per atom", "[dms_bias]") {
    std::string src_path = DMS_TEST_DIR + "ligand_ejm42_enriched.dms";
    std::string tmp_path = "test_bias_many_tmp.dms";

    REQUIRE(copy_file(src_path, tmp_path));

    // Inject 10 entries all for atom 0 (simulating N template atoms → 1 query atom)
    const int N = 10;
    std::vector<int>   ids(N, 0);
    std::vector<float> rx(N), ry(N), rz(N), vs(N), rp(N);
    for (int i = 0; i < N; i++) {
        rx[i] = static_cast<float>(i * 1.0);
        ry[i] = static_cast<float>(i * 2.0);
        rz[i] = static_cast<float>(i * 3.0);
        vs[i] = static_cast<float>(0.1 * (i + 1));
        rp[i] = 0.0f;
    }

    inject_bias_table(tmp_path, ids, rx, ry, rz, vs, rp);

    UDFlexMol flex;
    FFMinData ff;
    AtomTypeProps type_props;
    init_default_atom_type_props(type_props);

    REQUIRE_NOTHROW(read_ligand_dms_full(tmp_path, flex, ff, type_props, false));

    SECTION("all 10 entries loaded") {
        REQUIRE(flex.bias.rows.size() == 10);
    }

    SECTION("all entries refer to atom 0") {
        for (int i = 0; i < N; i++) {
            REQUIRE(flex.bias.rows[i].i == 0);
        }
    }

    SECTION("params are correct") {
        for (int i = 0; i < N; i++) {
            REQUIRE(flex.bias.rows[i].param[0] == Catch::Approx(i * 1.0f));
            REQUIRE(flex.bias.rows[i].param[1] == Catch::Approx(i * 2.0f));
            REQUIRE(flex.bias.rows[i].param[2] == Catch::Approx(i * 3.0f));
            REQUIRE(flex.bias.rows[i].param[3] == Catch::Approx(0.1f * (i + 1)));
        }
    }

    std::remove(tmp_path.c_str());
}


TEST_CASE("read_ligand_dms_full bias entries ordered by atom_id", "[dms_bias]") {
    std::string src_path = DMS_TEST_DIR + "ligand_ejm42_enriched.dms";
    std::string tmp_path = "test_bias_order_tmp.dms";

    REQUIRE(copy_file(src_path, tmp_path));

    // Inject entries for atoms {0, 0, 2, 2, 5} — grouped by atom_id
    std::vector<int>   ids = {0,    0,    2,    2,    5};
    std::vector<float> rx  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<float> ry  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> rz  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> vs  = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
    std::vector<float> rp  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    inject_bias_table(tmp_path, ids, rx, ry, rz, vs, rp);

    UDFlexMol flex;
    FFMinData ff;
    AtomTypeProps type_props;
    init_default_atom_type_props(type_props);

    REQUIRE_NOTHROW(read_ligand_dms_full(tmp_path, flex, ff, type_props, false));

    SECTION("correct count") {
        REQUIRE(flex.bias.rows.size() == 5);
    }

    SECTION("ordering preserved: atom_ids are non-decreasing") {
        for (size_t i = 1; i < flex.bias.rows.size(); i++) {
            REQUIRE(flex.bias.rows[i].i >= flex.bias.rows[i - 1].i);
        }
    }

    SECTION("grouping correct") {
        // Atoms 0: entries 0,1  Atoms 2: entries 2,3  Atom 5: entry 4
        REQUIRE(flex.bias.rows[0].i == 0);
        REQUIRE(flex.bias.rows[1].i == 0);
        REQUIRE(flex.bias.rows[2].i == 2);
        REQUIRE(flex.bias.rows[3].i == 2);
        REQUIRE(flex.bias.rows[4].i == 5);
    }

    SECTION("params match injected values") {
        REQUIRE(flex.bias.rows[0].param[0] == Catch::Approx(1.0f));
        REQUIRE(flex.bias.rows[1].param[0] == Catch::Approx(2.0f));
        REQUIRE(flex.bias.rows[4].param[0] == Catch::Approx(5.0f));
        REQUIRE(flex.bias.rows[4].param[3] == Catch::Approx(0.5f));
    }

    std::remove(tmp_path.c_str());
}

TEST_CASE("Fixed receptor H-bond bias validates the donor and rebases global acceptors", "[receptor_hbond]") {
    struct TempDms {
        std::string file = "test_receptor_hbond_" + std::to_string(getpid()) + ".dms";
        ~TempDms() { std::remove(file.c_str()); }
        void exec(const char* sql) {
            sqlite3* db = nullptr;
            REQUIRE(sqlite3_open(file.c_str(), &db) == SQLITE_OK);
            const int result = sqlite3_exec(db, sql, nullptr, nullptr, nullptr);
            sqlite3_close(db);
            REQUIRE(result == SQLITE_OK);
        }
    } dms;
    dms.exec("CREATE TABLE particle(id INTEGER PRIMARY KEY, anum, chain, resid, resname, name, x, y, z);"
             "INSERT INTO particle VALUES(10,7,'X',12,'ARG','NE',1,2,3),(11,1,'X',12,'ARG','HE',1,2,4);"
             "CREATE TABLE ud2_atom_props(atom_id, vina_type);"
             "INSERT INTO ud2_atom_props VALUES(10,5),(11,0);"
             "CREATE TABLE bond(p0,p1); INSERT INTO bond VALUES(11,10);"
             "CREATE TABLE ud2_molecules(molecule_id,mol_name,atom_offset,natom);"
             "INSERT INTO ud2_molecules VALUES(0,'a',0,2),(1,'b',2,2),(2,'c',4,2);"
             "CREATE TABLE ud2_hbond_acceptor(atom_id INTEGER PRIMARY KEY);"
             "INSERT INTO ud2_hbond_acceptor VALUES(4),(0);");
    DockParam dp;
    dp.bias_type = BT_RECEPTOR_HBOND;
    dp.hbond_donor = "X:12:ARG:NE:HE";
    AtomTypeProps types;
    init_default_atom_type_props(types);
    UDFlexMolList ligands(3);
    for (auto& m : ligands) {
        m.natom = 2;
        m.vina_types = {VN_TYPE_N_P, VN_TYPE_H};
    }
    auto load = [&]() { read_receptor_hbond_bias(dms.file, dms.file, dp, ligands, types); };
    REQUIRE_NOTHROW(load());
    REQUIRE(dp.hbond_dh[2] == 3);
    REQUIRE(dp.hbond_dh[5] == 4);
    REQUIRE(ligands[0].hbond_acceptors == std::vector<int>{0});
    REQUIRE(ligands[1].hbond_acceptors.empty());
    REQUIRE(ligands[2].hbond_acceptors == std::vector<int>{0});
    SECTION("an empty table clears prior assignments") {
        dms.exec("DELETE FROM ud2_hbond_acceptor");
        REQUIRE_NOTHROW(load());
        for (const auto& m : ligands) REQUIRE(m.hbond_acceptors.empty());
    }
    SECTION("single unmerged DMS") {
        dms.exec("DROP TABLE ud2_molecules; DELETE FROM ud2_hbond_acceptor WHERE atom_id=4");
        ligands.resize(1);
        REQUIRE_NOTHROW(load());
        REQUIRE(ligands.front().hbond_acceptors == std::vector<int>{0});
    }
    SECTION("automatic donor selects every bonded H exactly once in atom ID order") {
        dp.hbond_donor = "X:12:ARG:NE";
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_nh == 1);
        REQUIRE(dp.hbond_dh[5] == 4);
        dms.exec("INSERT INTO particle VALUES(9,1,'X',12,'ARG','HE2',1,3,3);"
                 "INSERT INTO ud2_atom_props VALUES(9,0); INSERT INTO bond VALUES(10,9)");
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_nh == 2);
        REQUIRE(dp.hbond_dh[4] == 3);
        REQUIRE(dp.hbond_dh[8] == 4);
        dp.hbond_donor = "X:12:ARG:NE:HE";
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_nh == 1);
        REQUIRE(dp.hbond_dh[5] == 4);
        REQUIRE(dp.hbond_dh[8] == 0);
        dp.hbond_donor = "X:12:ARG:NE";
        dms.exec("INSERT INTO bond VALUES(11,9)");
        REQUIRE_THROWS(load());
        dms.exec("DELETE FROM bond");
        REQUIRE_THROWS(load());
    }
    SECTION("automatic protein OH scores its cone while a named H remains pinned") {
        dms.exec("INSERT INTO particle VALUES(12,8,'X',20,'TYR','OH',0,0,0),"
                 "(13,1,'X',20,'TYR','HH',-0.334,-0.943,0),(14,6,'X',20,'TYR','CZ',1.4,0,0);"
                 "INSERT INTO ud2_atom_props VALUES(12,11),(13,0),(14,3);"
                 "INSERT INTO bond VALUES(13,12),(12,14)");
        dp.bias_k = Real(0.05);
        Real coords[6] = {-1,2.828,0, 0,0,0};
        auto score = [&]() {
            HostTermSet host(ligands[0], term_settings_of(dp));
            return host.energy(coords);
        };
        dp.hbond_donor = "X:20:TYR:OH";
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_receptor_cone);
        REQUIRE(dp.hbond_nh == 1);
        REQUIRE(dp.hbond_dh[3] == Real(1.4));
        REQUIRE(score() == Real(-6));
        dp.hbond_donor = "X:20:TYR:OH:HH";
        REQUIRE_NOTHROW(load());
        REQUIRE_FALSE(dp.hbond_receptor_cone);
        REQUIRE(dp.hbond_dh[4] == Real(-0.943));
        REQUIRE(score() == 0);
        dp.hbond_donor = "X:20:TYR:OH";
        dms.exec("UPDATE particle SET x=0 WHERE id=14");
        REQUIRE_THROWS(load());
        dms.exec("UPDATE particle SET x=1.4 WHERE id=14; INSERT INTO bond VALUES(14,12)");
        REQUIRE_THROWS(load());
    }
    SECTION("only pyramidal NH2 with a unique bonded heavy antecedent uses a protein cone") {
        dp.hbond_donor = "X:12:ARG:NE";
        dms.exec("UPDATE particle SET x=0,y=0,z=0 WHERE id=10;"
                 "UPDATE particle SET x=-0.5,y=0.866,z=0 WHERE id=11;"
                 "INSERT INTO particle VALUES(12,1,'X',12,'ARG','HE2',-0.5,-0.866,0),"
                 "(13,6,'X',12,'ARG','CZ',1.4,0,0);"
                 "INSERT INTO ud2_atom_props VALUES(12,0),(13,3);"
                 "INSERT INTO bond VALUES(10,12),(13,10)");
        REQUIRE_NOTHROW(load());
        REQUIRE_FALSE(dp.hbond_receptor_cone);
        REQUIRE(dp.hbond_nh == 2);
        dms.exec("UPDATE particle SET y=-0.4,z=0.75 WHERE id=12");
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_receptor_cone);
        REQUIRE(dp.hbond_nh == 1);
        dms.exec("INSERT INTO particle VALUES(14,6,'X',12,'ARG','CD',0.1,0,1.4);"
                 "INSERT INTO ud2_atom_props VALUES(14,3); INSERT INTO bond VALUES(10,14)");
        REQUIRE_NOTHROW(load());
        REQUIRE_FALSE(dp.hbond_receptor_cone);
        REQUIRE(dp.hbond_nh == 2);
    }
    SECTION("receptor acceptor requires bonded ligand donors and resets the previous map") {
        dms.exec("INSERT INTO particle VALUES(12,8,'X',12,'ARG','O',2,3,4);"
                 "INSERT INTO ud2_atom_props VALUES(12,10)");
        dp.hbond_acceptor = "X:12:ARG:O";
        REQUIRE_THROWS(load());  // both selectors
        dp.hbond_donor.clear();
        REQUIRE_THROWS(load());  // missing donor table
        dms.exec("CREATE TABLE ud2_hbond_donor(atom_id INTEGER PRIMARY KEY)");
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_nh == 0);
        REQUIRE(dp.hbond_dh[0] == 2);
        REQUIRE(dp.hbond_dh[5] == 0);
        for (const auto& m : ligands) {
            REQUIRE(m.hbond_acceptors.empty());
            REQUIRE(m.hbond_donor_pairs.empty());
        }
        // Two four-atom ligands. Global donor 5 is local atom 1 on the second.
        dms.exec("DELETE FROM ud2_molecules;"
                 "INSERT INTO ud2_molecules VALUES(0,'a',0,4),(1,'b',4,4);"
                 "INSERT INTO ud2_hbond_donor VALUES(5)");
        ligands.resize(2);
        for (auto& m : ligands) {
            m.natom = 4;
            m.vina_types = {VN_TYPE_C_P, VN_TYPE_N_D, VN_TYPE_H, VN_TYPE_H};
            m.coords = {1,0,0, 0,0,0, -0.5,0.866,0, -0.5,-0.866,0};
        }
        REQUIRE_THROWS(load());  // no attached H
        dms.exec("INSERT INTO bond VALUES(5,7),(6,5),(4,5)");
        REQUIRE_NOTHROW(load());
        REQUIRE(ligands[0].hbond_donor_pairs.empty());
        const std::vector<int> planar{1,2,1,3};
        REQUIRE(ligands[1].hbond_donor_pairs == planar);
        ligands[1].coords[10] = Real(-0.4);
        ligands[1].coords[11] = Real(0.75);
        REQUIRE_NOTHROW(load());
        const std::vector<int> cone{1,-1};
        REQUIRE(ligands[1].hbond_donor_pairs == cone);
        dp.hbond_acceptor = "X:12:ARG:O:HE";
        REQUIRE_THROWS(load());
        dp.hbond_acceptor = "X:12:ARG:NE";
        REQUIRE_THROWS(load());  // typed as donor only
        dp.hbond_acceptor = "X:12:ARG:O";
        ligands[1].vina_types[1] = VN_TYPE_N_P;
        REQUIRE_THROWS(load());
        ligands[1].vina_types[1] = VN_TYPE_N_D;
        dms.exec("INSERT INTO bond VALUES(6,4)");
        REQUIRE_THROWS(load());  // shared H
        dms.exec("DELETE FROM bond WHERE p0=6 AND p1=4; INSERT INTO bond VALUES(5,0)");
        REQUIRE_THROWS(load());  // cross-molecule bond
    }
    SECTION("mixed sites share partner tables and preserve both roles through ID rebasing") {
        dms.exec("INSERT INTO particle VALUES(12,8,'X',12,'ARG','O',2,3,4);"
                 "INSERT INTO ud2_atom_props VALUES(12,10)");
        dp.hbond_sites = {{"X:12:ARG:NE",""},{"","X:12:ARG:O"}};
        REQUIRE_THROWS(load()); // cannot mix selectors and sites
        dp.hbond_donor.clear();
        REQUIRE_THROWS(load()); // missing ud2_hbond_donor
        for (auto& m : ligands) {
            m.vina_types = {VN_TYPE_N_DA,VN_TYPE_H};
            m.coords = {0,0,0, 0,1,0};
        }
        dms.exec("CREATE TABLE ud2_hbond_donor(atom_id INTEGER PRIMARY KEY);"
                 "INSERT INTO ud2_hbond_donor VALUES(2),(4);"
                 "INSERT INTO bond VALUES(2,3),(5,4)");
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_resolved.size() == 2);
        REQUIRE(dp.hbond_resolved[0].nh == 1);
        REQUIRE(dp.hbond_resolved[0].dh[5] == 4);
        REQUIRE(dp.hbond_resolved[1].nh == 0);
        REQUIRE(dp.hbond_resolved[1].dh[0] == 2);
        const std::vector<int> pair{0,1};
        REQUIRE(ligands[0].hbond_donor_pairs.empty());
        REQUIRE(ligands[0].hbond_acceptors == std::vector<int>{0});
        REQUIRE(ligands[1].hbond_donor_pairs == pair);
        REQUIRE(ligands[1].hbond_acceptors.empty());
        REQUIRE(ligands[2].hbond_donor_pairs == pair);
        REQUIRE(ligands[2].hbond_acceptors == std::vector<int>{0});
        dp.hbond_sites.push_back({"X:012:ARG:NE:HE",""});
        REQUIRE_THROWS_AS(load(), std::invalid_argument); // aliases resolve to one heavy particle
        dp.hbond_sites.pop_back();
        dms.exec("DROP TABLE ud2_hbond_acceptor");
        REQUIRE_THROWS(load());
        dp.hbond_sites = {{"","X:12:ARG:O"}};
        REQUIRE_NOTHROW(load()); // no ligand acceptor table needed
        REQUIRE(ligands[2].hbond_acceptors.empty());
        REQUIRE(ligands[2].hbond_donor_pairs == pair);
        dp.hbond_sites.clear();
        dp.hbond_acceptor = "X:12:ARG:O";
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_resolved.empty());
        REQUIRE(dp.hbond_nh == 0);
    }
    SECTION("two receptor donors require one table and do not duplicate ligand partners") {
        dms.exec("INSERT INTO particle VALUES(12,7,'X',12,'ARG','NH1',2,3,4),"
                 "(13,1,'X',12,'ARG','HH11',2,3,5);"
                 "INSERT INTO ud2_atom_props VALUES(12,5),(13,0); INSERT INTO bond VALUES(12,13)");
        dp.hbond_donor.clear();
        dp.hbond_sites = {{"X:12:ARG:NE:HE",""},{"X:12:ARG:NH1",""}};
        REQUIRE_NOTHROW(load());
        REQUIRE(dp.hbond_resolved.size() == 2);
        REQUIRE(ligands[2].hbond_acceptors == std::vector<int>{0});
        REQUIRE(ligands[2].hbond_donor_pairs.empty());
    }
    SECTION("invalid donor selector") {
        for (const char* value : {"", "X:12:ARG", "X:12:ARG:NE:", "X:12x:ARG:NE:HE", "X:12:ARG:NE:HE:",
                                  "X:12:ARG:HE:NE", "A:12:ARG:NE:HE", "X:12:ARG:NE:HZ"}) {
            dp.hbond_donor = value;
            REQUIRE_THROWS(load());
        }
    }
    SECTION("invalid DMS inputs fail closed") {
        for (const char* bad : {
                 "DROP TABLE ud2_hbond_acceptor",
                 "INSERT INTO ud2_hbond_acceptor VALUES(6)",
                 "INSERT INTO ud2_hbond_acceptor VALUES(1)",
                 "INSERT INTO ud2_hbond_acceptor VALUES(-1)",
                 "INSERT INTO ud2_hbond_acceptor VALUES(4294967296)",
                 "DELETE FROM bond", "INSERT INTO bond VALUES(10,11)",
                 "UPDATE ud2_atom_props SET vina_type=4 WHERE atom_id=10",
                 "UPDATE particle SET z=3 WHERE id=11", "UPDATE particle SET z=NULL WHERE id=10",
                 "INSERT INTO particle VALUES(12,1,'X',12,'ARG','HE',1,2,4)"}) {
            CAPTURE(bad);
            TempDms malformed;
            malformed.file = dms.file + ".invalid";
            REQUIRE(copy_file(dms.file, malformed.file));
            malformed.exec(bad);
            REQUIRE_THROWS(read_receptor_hbond_bias(malformed.file, malformed.file, dp, ligands, types));
        }
    }
}

namespace {
struct RingTestDms {
    std::string file = "test_receptor_rings_" + std::to_string(getpid()) + ".dms";
    ~RingTestDms() { std::remove(file.c_str()); }
    void exec(const char* sql) {
        sqlite3* db = nullptr;
        REQUIRE(sqlite3_open(file.c_str(), &db) == SQLITE_OK);
        const int result = sqlite3_exec(db, sql, nullptr, nullptr, nullptr);
        sqlite3_close(db);
        REQUIRE(result == SQLITE_OK);
    }
};
} // namespace

TEST_CASE("Receptor cation-pi centers and ligand cycles are validated before publishing", "[receptor_cation_pi][dms_bias]") {
    RingTestDms dms;
    // Use one file with disjoint ligand and protein indices. Ligand 0 has no
    // ring, ligand 1 has a five- and a six-membered ring sharing the 3–4 edge.
    dms.exec("CREATE TABLE particle(id INTEGER PRIMARY KEY,anum,chain,resid,resname,name,x,y,z,formal_charge);"
             "INSERT INTO particle VALUES(20,7,'X',12,'ARG','NE',1,2,3,0),"
             "(21,7,'X',12,'ARG','NH1',2,4,3,1),(22,7,'X',12,'ARG','NH2',3,3,3,0),"
             "(23,6,'X',12,'ARG','CZ',2,3,3,0),(24,7,'X',24,'LYS','NZ',4,5,6,1),"
             "(25,6,'X',24,'LYS','CE',4,5,4.5,0);"
             "CREATE TABLE ud2_atom_props(atom_id,vina_type);"
             "INSERT INTO ud2_atom_props VALUES(20,5),(21,5),(22,5),(23,3),(24,5),(25,3);"
             "CREATE TABLE bond(p0,p1);"
             "INSERT INTO bond VALUES(20,23),(23,21),(23,22),(24,25),"
             "(2,3),(3,4),(5,4),(5,6),(6,2),(4,7),(7,8),(8,9),(9,10),(10,3);"
             "CREATE TABLE ud2_molecules(molecule_id,mol_name,atom_offset,natom);"
             "INSERT INTO ud2_molecules VALUES(0,'a',0,2),(1,'b',2,9);"
             "CREATE TABLE ud2_formal_charges(atom_id,formal_charge);"
             "CREATE TABLE ud2_cation_pi_atoms(ring_row,pos,atom_id,PRIMARY KEY(ring_row,pos));"
             "INSERT INTO ud2_cation_pi_atoms VALUES(0,0,2),(0,3,5),(0,1,3),(0,2,4),(0,4,6),"
             "(1,0,3),(1,1,4),(1,2,7),(1,3,8),(1,4,9),(1,5,10);");
    dms.exec("INSERT INTO particle(id,anum,formal_charge) SELECT DISTINCT atom_id,6,0 FROM ud2_cation_pi_atoms");
    UDFlexMolList ligands(2);
    ligands[0].natom = 2;
    ligands[1].natom = 9;
    for (auto& m : ligands) {
        m.vina_types.assign(m.natom, VN_TYPE_C_H);
        m.aromatic.assign(m.natom, 1);
    }
    DockParam dp;
    dp.bias_type = BT_RECEPTOR_CATION_PI;
    dp.cation_sites = {"X:12:ARG", "X:24:LYS"};
    auto load = [&]() { read_receptor_cation_pi_bias(dms.file, dms.file, dp, ligands); };
    REQUIRE_NOTHROW(load());
    REQUIRE(dp.cation_resolved.size() == 2);
    REQUIRE(dp.cation_resolved[0].xyz[0] == Real(2));
    REQUIRE(dp.cation_resolved[0].xyz[1] == Real(3));
    REQUIRE(dp.cation_resolved[0].xyz[2] == Real(3));
    REQUIRE(dp.cation_resolved[1].xyz[0] == Real(4));
    REQUIRE(dp.cation_resolved[1].xyz[1] == Real(5));
    REQUIRE(dp.cation_resolved[1].xyz[2] == Real(6));
    REQUIRE(ligands[0].cation_rings.empty());
    const auto& cycles = ligands[1].cation_rings;
    REQUIRE(cycles.size() == 2);
    REQUIRE(cycles[0].n == 5);
    REQUIRE(cycles[0].atoms[3] == 3);
    REQUIRE(cycles[1].n == 6);
    REQUIRE(cycles[1].atoms[0] == 1);
    REQUIRE(cycles[1].atoms[5] == 8);

    SECTION("empty table clears previous assignments") {
        dms.exec("DELETE FROM ud2_cation_pi_atoms");
        REQUIRE_NOTHROW(load());
        REQUIRE(cycles.empty());
    }
    SECTION("a single unmerged ligand uses original IDs") {
        dms.exec("DROP TABLE ud2_molecules");
        ligands.resize(1);
        ligands[0].natom = 11;
        ligands[0].vina_types.resize(11, VN_TYPE_C_H);
        ligands[0].aromatic.resize(11, 1);
        REQUIRE_NOTHROW(load());
        REQUIRE(ligands[0].cation_rings.at(0).atoms[0] == 2);
    }
    SECTION("every ring member must be aromatic and heavy") {
        ligands[1].aromatic[3] = 0;
        REQUIRE_THROWS(load());
        ligands[1].aromatic[3] = 1;
        ligands[1].vina_types[3] = VN_TYPE_H;
        REQUIRE_THROWS(load());
    }
    SECTION("invalid sites cannot silently disable the term") {
        for (const char* bad : {"", "X:12", ":12:ARG", "X:12:ARG:", "X:12:ARG:CZ", "X:12x:ARG",
                                "X:12:HIS", "A:12:ARG", "X:24:ARG"}) {
            CAPTURE(bad);
            dp.cation_sites = {bad};
            REQUIRE_THROWS(load());
        }
        dp.cation_sites = {"X:12:ARG", "X:012:ARG"};
        REQUIRE_THROWS_AS(load(), std::invalid_argument);
        dp.cation_sites.clear();
        REQUIRE_THROWS(load());
        dp.cation_sites.assign(MAX_CATION_SITES+1, "X:12:ARG");
        REQUIRE_THROWS(load());
    }
    SECTION("malformed DMS data fail without replacing the last valid result") {
        dp.cation_sites = {"X:24:LYS", "X:12:ARG"};
        for (const char* bad : {
                 "DROP TABLE ud2_cation_pi_atoms",
                 "UPDATE ud2_cation_pi_atoms SET atom_id=1 WHERE atom_id=6",
                 "UPDATE ud2_cation_pi_atoms SET atom_id=11 WHERE atom_id=6",
                 "UPDATE ud2_cation_pi_atoms SET atom_id=4294967298 WHERE atom_id=2",
                 "UPDATE ud2_cation_pi_atoms SET atom_id=NULL WHERE atom_id=2",
                 "UPDATE ud2_cation_pi_atoms SET pos=6 WHERE atom_id=6",
                 "UPDATE ud2_cation_pi_atoms SET ring_row=2 WHERE ring_row=1",
                 "DELETE FROM ud2_cation_pi_atoms WHERE atom_id=6",
                 "INSERT INTO ud2_cation_pi_atoms VALUES(1,6,2)",
                 "INSERT INTO ud2_cation_pi_atoms SELECT 2,4-pos,atom_id FROM ud2_cation_pi_atoms WHERE ring_row=0",
                 "DELETE FROM bond WHERE p0=6 AND p1=2",
                 "UPDATE particle SET formal_charge=1 WHERE id=4",
                 "INSERT INTO ud2_formal_charges VALUES(4,-1)",
                 "DELETE FROM bond WHERE p0=23 AND p1=21",
                 "DELETE FROM particle WHERE id=24",
                 "UPDATE particle SET z=NULL WHERE id=20",
                 "UPDATE particle SET anum=8 WHERE id=21",
                 "UPDATE ud2_atom_props SET vina_type=4 WHERE atom_id=24",
                 "INSERT INTO particle VALUES(26,7,'X',12,'ARG','NE',1,2,3,0);"
                 "INSERT INTO ud2_atom_props VALUES(26,5)"}) {
            CAPTURE(bad);
            RingTestDms malformed;
            malformed.file = dms.file + ".invalid";
            REQUIRE(copy_file(dms.file, malformed.file));
            malformed.exec(bad);
            REQUIRE_THROWS(read_receptor_cation_pi_bias(malformed.file, malformed.file, dp, ligands));
            REQUIRE(dp.cation_resolved[0].xyz[0] == Real(2));
            REQUIRE(cycles.size() == 2);
        }
    }
}

TEST_CASE("Aromatic receptor frames and neutral histidine require intact typed rings",
          "[receptor_pi_pi][dms_bias]") {
    RingTestDms dms;
    // Fused pentagon and hexagon share the CD2--CE2 edge. Separate translated
    // copies exercise the two monocyclic templates and both histidine tautomers.
    dms.exec(R"SQL(
        CREATE TABLE particle(id INTEGER PRIMARY KEY,anum,chain,resid,resname,name,x,y,z,charge,formal_charge);
        INSERT INTO particle VALUES
            (10,6,'X',1,'TRP','CD2',-0.7,0,0,0,0),
            (11,6,'X',1,'TRP','CE2',0.7,0,0,0,0),
            (12,7,'X',1,'TRP','NE1',1.1326,-1.3315,0,0,0),
            (13,6,'X',1,'TRP','CD1',0,-2.1544,0,0,0),
            (14,6,'X',1,'TRP','CG',-1.1326,-1.3315,0,0,0),
            (15,6,'X',1,'TRP','CZ2',1.4,1.2124,0,0,0),
            (16,6,'X',1,'TRP','CH2',0.7,2.4249,0,0,0),
            (17,6,'X',1,'TRP','CZ3',-0.7,2.4249,0,0,0),
            (18,6,'X',1,'TRP','CE3',-1.4,1.2124,0,0,0),
            (25,1,'X',2,'HIS','HE2',0,-3.15,5,0,0);
        INSERT INTO particle SELECT id+10,CASE WHEN id IN (11,13) THEN 7 ELSE 6 END,chain,2,'HIS',
            CASE id WHEN 10 THEN 'CG' WHEN 11 THEN 'ND1' WHEN 12 THEN 'CE1'
                    WHEN 13 THEN 'NE2' ELSE 'CD2' END,x,y,z+5,0,0 FROM particle WHERE id BETWEEN 10 AND 14;
        INSERT INTO particle SELECT id+20,6,chain,3,'PHE',
            CASE id WHEN 10 THEN 'CG' WHEN 11 THEN 'CD1' WHEN 15 THEN 'CE1'
                    WHEN 16 THEN 'CZ' WHEN 17 THEN 'CE2' ELSE 'CD2' END,x,y,z+10,0,0
            FROM particle WHERE id IN (10,11,15,16,17,18);
        INSERT INTO particle SELECT id+10,6,chain,4,'TYR',name,x,y,z+5,0,0 FROM particle WHERE resid=3;
        CREATE TABLE ud2_atom_props(atom_id,vina_type);
        INSERT INTO ud2_atom_props SELECT id,
            CASE WHEN anum=1 THEN 0 WHEN id=21 THEN 6 WHEN anum=7 THEN 5 ELSE 2 END FROM particle;
        CREATE TABLE bond(p0,p1);
        INSERT INTO bond VALUES (10,11),(11,12),(12,13),(13,14),(14,10),(11,15),(15,16),(16,17),(17,18),(18,10),
            (20,21),(21,22),(22,23),(23,24),(24,20),(23,25),(30,31),(31,35),(35,36),(36,37),(37,38),(38,30),
            (40,41),(41,45),(45,46),(46,47),(47,48),(48,40),(0,1),(1,2),(2,3),(3,4),(4,5),(5,0);
        CREATE TABLE ud2_cation_pi_atoms(ring_row,pos,atom_id,PRIMARY KEY(ring_row,pos));
        INSERT INTO ud2_cation_pi_atoms VALUES (0,0,0),(0,1,1),(0,2,2),(0,3,3),(0,4,4),(0,5,5);
        INSERT INTO particle(id,anum,formal_charge) SELECT atom_id,6,0 FROM ud2_cation_pi_atoms;
    )SQL");
    UDFlexMolList ligands(1);
    ligands[0].natom = 6;
    ligands[0].vina_types.assign(6,VN_TYPE_C_H);
    ligands[0].aromatic.assign(6,1);
    DockParam dp;
    dp.aromatic_sites = {{"X:1:TRP",PI_AUTO},{"X:2:HIS",PI_PARALLEL},
                         {"X:3:PHE",PI_T_SHAPED},{"X:4:TYR",PI_AUTO}};
    auto load = [&]() { read_receptor_pi_pi_bias(dms.file,dms.file,dp,ligands); };
    REQUIRE_NOTHROW(load());
    const auto& sites = dp.aromatic_resolved;
    REQUIRE(sites.size() == 4);
    REQUIRE(sites[0].count == 2);
    REQUIRE(sites[1].count == 1);
    REQUIRE(sites[1].geometry == PI_PARALLEL);
    REQUIRE(sites[2].geometry == PI_T_SHAPED);
    REQUIRE(std::abs(sites[0].frames[0].c[1]+0.96348) < 1e-4);
    REQUIRE(std::abs(sites[0].frames[1].c[1]-1.21243) < 1e-4);
    for (size_t i=0; i<sites.size(); ++i) {
        for (int j=0; j<sites[i].count; ++j) {
            const auto& f = sites[i].frames[j];
            REQUIRE(std::abs(f.c[0]) < 1e-6);
            REQUIRE(std::abs(f.c[2]-Real(5*i)) < 1e-6);
            REQUIRE(std::abs(f.n[2]) == Real(1));
        }
    }
    REQUIRE(ligands[0].cation_rings.size() == 1);
    REQUIRE(ligands[0].cation_rings[0].n == 6);

    SECTION("the other neutral tautomer is allowed, including with no ligand rings") {
        dms.exec("UPDATE ud2_atom_props SET vina_type=11-vina_type WHERE atom_id IN (21,23);"
                 "UPDATE bond SET p0=21 WHERE p1=25; UPDATE particle SET name='HD1',x=1.29,y=0.81 WHERE id=25;"
                 "DELETE FROM ud2_cation_pi_atoms");
        REQUIRE_NOTHROW(load());
        REQUIRE(ligands[0].cation_rings.empty());
    }
    SECTION("invalid and repeated sites are rejected") {
        for (const char* bad : {"X:1", "X:1:TRP:", "X:1:TRP:CD2", "X:1:LYS", "X:2:HIP", "Z:1:TRP", "X:A:HIS"}) {
            CAPTURE(bad);
            dp.aromatic_sites = {{bad,PI_AUTO}};
            REQUIRE_THROWS(load());
        }
        dp.aromatic_sites = {{"X:1:TRP",PI_PARALLEL},{"X:01:TRP",PI_T_SHAPED}};
        REQUIRE_THROWS_AS(load(),std::invalid_argument);
        dp.aromatic_sites.clear();
        REQUIRE_THROWS(load());
        dp.aromatic_sites.assign(MAX_AROMATIC_SITES+1,{"X:1:TRP",PI_AUTO});
        REQUIRE_THROWS(load());
    }
    SECTION("bad frames, incompatible protonation and invalid graphs fail before publishing") {
        for (const char* bad : {
            "DELETE FROM particle WHERE id=16",
            "UPDATE particle SET x=NULL WHERE id=36",
            "UPDATE particle SET x=0,y=0 WHERE resid=3",
            "UPDATE particle SET z=11.3 WHERE id=35",
            "UPDATE particle SET anum=8 WHERE id=13",
            "UPDATE particle SET formal_charge=1 WHERE id=21",
            "UPDATE particle SET charge=1 WHERE id=23",
            "UPDATE ud2_atom_props SET vina_type=5 WHERE atom_id=21",
            "UPDATE ud2_atom_props SET vina_type=6 WHERE atom_id=12",
            "DELETE FROM ud2_atom_props WHERE atom_id=16",
            "INSERT INTO ud2_atom_props VALUES(16,2)",
            "DELETE FROM bond WHERE p1=25",
            "INSERT INTO bond VALUES(21,25)",
            "DELETE FROM bond WHERE p0=10 AND p1=11",
            "INSERT INTO bond VALUES(12,14)",
            "INSERT INTO bond VALUES(15,11)",
            "UPDATE bond SET p0=4294967306 WHERE p0=10 AND p1=11",
            "DROP TABLE ud2_cation_pi_atoms",
            "UPDATE ud2_cation_pi_atoms SET pos=7 WHERE pos=3"}) {
            CAPTURE(bad);
            RingTestDms malformed;
            malformed.file = dms.file + ".invalid";
            REQUIRE(copy_file(dms.file,malformed.file));
            malformed.exec(bad);
            REQUIRE_THROWS(read_receptor_pi_pi_bias(malformed.file,malformed.file,dp,ligands));
            REQUIRE(sites.size() == 4);
            REQUIRE(ligands[0].cation_rings.size() == 1);
        }
    }
}
