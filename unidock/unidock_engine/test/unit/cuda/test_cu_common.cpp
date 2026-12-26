#include <catch2/catch_amalgamated.hpp>
#include <cmath>
#include <cstring>
#include "cuda/common.cuh"
#include "cuda/maps.cuh"

bool check_initial_pose_gpu();

TEST_CASE("Initial pose draws have one owner per stream and valid center bins", "[test_cuda][initial_pose]") {
    REQUIRE(check_initial_pose_gpu());
}

std::vector<Real> screening_probe_gpu(const std::vector<Real>& coords, const FlexParamVina& param,
                                      const int* words);


TEST_CASE("Screening neighbors preserve CSR order, including empty and single-entry rows", "[test_cuda][intra]"){
    AtomTypeProps props{};
    init_default_atom_type_props(props);
    const int types[] = {2, 0, 12, 2, 0};
    const int pairs[] = {3, 2, 0, 3, 1, 3};
    std::vector<int> start, nbr;
    build_intra_csr(pairs, 3, 5, start, nbr);
    REQUIRE(start == std::vector<int>{0, 1, 2, 3, 6, 6});
    REQUIRE(nbr == std::vector<int>{3, 3, 3, 2, 0, 1});
    std::vector<int> words(nbr.size());
    intra_screen::pack(words.data(), 5, start.data(), nbr.data(), types, props);
    for (size_t k = 0; k < words.size(); ++k){
        CHECK((words[k] >> intra_screen::INDEX_SHIFT) == nbr[k]);
        CHECK((words[k] & intra_screen::TYPE_MASK) == types[nbr[k]]);
    }
    build_intra_csr(nullptr, 0, 5, start, nbr);
    REQUIRE(start == std::vector<int>(6, 0));
    int untouched = -1;
    intra_screen::pack(&untouched, 5, start.data(), nbr.data(), types, props);
    CHECK(untouched == -1);
}


TEST_CASE("Packed Vina pairs match direct energy and derivative for custom types", "[test_cuda][intra]"){
    AtomTypeProps props{};
    props.num_types = MAX_VN_TYPES;
    for (int i = 0; i < MAX_VN_TYPES; ++i){
        props.is_hydrogen[i] = i == 17;
        props.is_hydrophobic[i] = i & 1;
        props.is_donor[i] = i & 2;
        props.is_acceptor[i] = i & 4;
    }
    const int start[] = {0, 1, 2};
    const int nbr[] = {1, 0};
    Vina score;
    for (int a = 0; a < MAX_VN_TYPES; ++a){
        for (int b = 0; b < MAX_VN_TYPES; ++b){
            const int types[] = {a, b};
            int words[2];
            intra_screen::pack(words, 2, start, nbr, types, props);
            for (int i = 0; i < 2; ++i){
                const int word = words[i];
                const int u = types[i], v = types[1 - i];
                REQUIRE((word & intra_screen::TYPE_MASK) == v);
                for (Real d : {Real(-1), Real(-0.4), Real(0), Real(0.8), Real(2)}){
                    Real f, expected_f;
                    const Real e = score.eval_ef_pair(d, word & intra_screen::HYDROGEN,
                        word & intra_screen::HYDROPHOBIC, word & intra_screen::HBOND, &f);
                    const Real expected = score.eval_ef(d, u, v, &expected_f, props);
                    REQUIRE(e == expected);
                    REQUIRE(f == expected_f);
                }
            }
        }
    }
}


TEST_CASE("Screening GPU preserves CSR energy and Cartesian derivatives", "[test_cuda][intra][screening]"){
    AtomTypeProps props{};
    init_default_atom_type_props(props);
    // A remote, nonpolar receptor produces real maps with zero energy and gradient.
    // This isolates the intraligand contribution without bypassing the GRID kernel.
    UDFixMol receptor{};
    receptor.natom = 1;
    receptor.coords = {40, 0, 0};
    receptor.vina_types = {VN_TYPE_C_H};
    DockParam dp;
    dp.box = {-1, 14, -1, 14, -1, 14};
    dp.grid_spacing = 1;
    dp.grid_margin = 0;
    init_constants(dp, props);
    upload_receptor_grid(receptor.coords.data(), receptor.vina_types.data(), receptor.natom, props);
    struct Cleanup {
        ~Cleanup(){ free_receptor_maps(); free_receptor_grid(); }
    } cleanup;

    constexpr int n = 96;
    const int pattern[] = {VN_TYPE_C_H, VN_TYPE_C_H, VN_TYPE_N_D, VN_TYPE_O_A, VN_TYPE_H};
    std::vector<int> types(n), pairs = {1, 2};
    std::vector<Real> coords;
    // Row 0 is empty, row 1 has one neighbor, and longer rows cross the 8 A cutoff.
    for (int i = 0; i < n; ++i){
        types[i] = pattern[i % 5];
        coords.insert(coords.end(), {Real(3.125 * (i % 5)), Real(2 * (i / 5 % 5)), Real(3 * (i / 25))});
        if (i >= 2) for (int j = i + 1; j < n; ++j) pairs.insert(pairs.end(), {i, j});
    }
    std::string summary;
    const bool built = build_receptor_maps(receptor, props, {}, dp, types, n, summary);
    INFO(summary);
    REQUIRE(built);
    FlexParamVina p{};
    p.atom_types = types.data();
    p.pairs_intra = pairs.data();
    for (int count : {8, INTRA_CSR_MAX_PAIRS, INTRA_CSR_MAX_PAIRS + 1}){
        CAPTURE(count);
        REQUIRE(2 * count <= int(pairs.size()));
        p.npair_intra = count;
        std::vector<int> start, nbr;
        build_intra_csr(p.pairs_intra, count, n, start, nbr);
        std::vector<int> words(nbr.size());
        intra_screen::pack(words.data(), n, start.data(), nbr.data(), p.atom_types, props);
        const auto plain = screening_probe_gpu(coords, p, nullptr);
        REQUIRE(std::isfinite(plain[0]));
        REQUIRE(plain[0] != 0);
        if (count <= INTRA_CSR_MAX_PAIRS){
            const auto packed = screening_probe_gpu(coords, p, words.data());
            for (size_t i = 0; i < plain.size(); ++i){
                CAPTURE(i, plain[i], packed[i]);
                REQUIRE(std::isfinite(plain[i]));
                REQUIRE(std::memcmp(&plain[i], &packed[i], sizeof(Real)) == 0);
            }
        }
        // Mark every packed edge inactive. This catches a test that accidentally runs
        // the plain path twice, and verifies the compact path ignores packed edges.
        for (int& word : words) word |= intra_screen::HYDROGEN;
        const auto control = screening_probe_gpu(coords, p, words.data());
        if (count <= INTRA_CSR_MAX_PAIRS){
            for (Real v : control) REQUIRE(v == 0);
        } else {
            REQUIRE(control[0] == plain[0]);
        }
    }
}
