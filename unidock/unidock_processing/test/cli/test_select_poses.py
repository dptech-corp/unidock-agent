"""Saved engine pose selection, in the original ligand and receptor frame."""
import csv
import json
import sqlite3
from contextlib import closing

import pytest
from rdkit import Chem

from unidock_processing.cli.select_poses import main, select_poses


@pytest.fixture
def args(tmp_path):
    ligand, receptor = tmp_path / "lig.dms", tmp_path / "rec.dms"
    with closing(sqlite3.connect(receptor)) as db:
        db.executescript("""
            CREATE TABLE particle(id, chain, resid, resname, name, anum, x, y, z);
            INSERT INTO particle VALUES (4,'A',12,'SER','OG',8,0,0,0),(8,'A',12,'SER','HG',1,1,0,0);
            CREATE TABLE bond(p0,p1);
            INSERT INTO bond VALUES (8,4);
        """)
    with closing(sqlite3.connect(ligand)) as db:
        db.executescript("""
            CREATE TABLE ud2_molecules(molecule_id,mol_name,atom_offset,natom);
            INSERT INTO ud2_molecules VALUES (7,'MOL_7',0,4);
            CREATE TABLE ud2_metadata(molecule_id,key,value);
            INSERT INTO ud2_metadata VALUES (7,'original_name','title');
            CREATE TABLE ud2_sdf_properties(molecule_id,key,value);
            INSERT INTO ud2_sdf_properties VALUES (7,'source','unique-id');
            CREATE TABLE ud2_torsions(molecule_id,ff_only);
            INSERT INTO ud2_torsions VALUES (7,0),(7,1);
            CREATE TABLE particle(id,anum);
            INSERT INTO particle VALUES (0,6),(1,8),(2,1),(3,1);
            CREATE TABLE bond(p0,p1);
            INSERT INTO bond VALUES (1,0),(0,2),(0,3);
        """)
    return dict(poses=[tmp_path / "in.sdf"], ligand_dms=ligand, receptor_dms=receptor,
                donor="A:12:SER:OG:HG", output_dir=tmp_path / "out")


def pose(index, x=3.5, score=-5, box=0, bias=0):
    # D=(0,0,0), H=(1,0,0). At x=3.5 the carbonyl O is on both distance cutoffs.
    lines = ["title", "     UniDock2       3D", "", "  4  3  0  0  0  0  0  0  0  0999 V2000"]
    for symbol, dx, y in [("C", 1.2, 0), ("O", 0, 0), ("H", 1.7, 1), ("H", 1.7, -1)]:
        lines.append(f"{x+dx:10.4f}{y:10.4f}{0:10.4f} {symbol}   0  0  0")
    lines.extend(["  1  2  2  0", "  1  3  1  0", "  1  4  1  0", "M  END"])
    props = dict(source="unique-id", ud2_molecule_name="title", ud2_pose_index=index,
                 vina_pose_score=score, vina_inter=-6, vina_box_penalty=box, vina_intra=-1,
                 vina_intra_inter=-7 + box, vina_affinity_score=-3, vina_binding_free_energy=-3,
                 vina_torsion_number_energy=1, ud2_bias_energy=bias)
    return "\n".join(lines) + "\n" + "".join(f">  <{k}>\n{v}\n\n" for k, v in props.items()) + "$$$$\n"


def result(out):
    with (out / "selection.csv").open() as table:
        row, = csv.DictReader(table)
    return row


def test_cli_two_winners_split_reversed_order_and_rebase(args):
    first, = args["poses"]
    second = first.with_name("second.sdf")
    best = pose(4, x=5, score=-12, box=1, bias=20)
    hit = pose(2, score=-8, bias=10)
    first.write_text("".join(pose(i) for i in range(9, 4, -1)) + best + pose(3, score=-8))
    second.write_text(hit + pose(1, score=-11, box=.001) + pose(0, x=0.1, score=-10))
    initial = [p.read_bytes() for p in (first, second)]
    out = args["output_dir"]
    main(["--poses", str(first), str(second), "--ligand-dms", str(args["ligand_dms"]),
          "--receptor-dms", str(args["receptor_dms"]), "--donor", args["donor"],
          "--id-property", "source", "--output-dir", str(out)])
    row = result(out)
    assert row["id"] == "unique-id" and row["miss_reason"] == "" and row["nrot"] == "2"
    assert (row["best_rank"], row["qualified_rank"], row["acceptor_index"]) == ("5", "3", "1")
    assert [float(row[k]) for k in ("da_A", "ha_A", "dha_deg")] == [3.5, 2.5, 180]
    for kind, filename, block, index, energy, bias in (
        ("best", "best_vina.sdf", best, 4, -5, 20),
        ("qualified", "qualified.sdf", hit, 2, -6, 10),
    ):
        path = out / filename
        assert path.read_text().partition("M  END")[0] == block.partition("M  END")[0]
        mol, = Chem.SDMolSupplier(str(path), removeHs=False)
        assert mol is not None and mol.GetNumAtoms() == 4
        assert mol.GetProp("ud2_pose_index") == str(index)
        assert mol.GetProp("ud2_bias_energy") == str(bias)
        affinity = energy / (1 + .05846 * 2)
        assert float(row[kind + "_affinity"]) == pytest.approx(affinity)
        assert mol.GetDoubleProp("vina_affinity_score") == pytest.approx(affinity)
        assert mol.GetDoubleProp("vina_binding_free_energy") == pytest.approx(affinity)
        assert mol.GetDoubleProp("vina_torsion_number_energy") == pytest.approx(affinity - energy)
        assert mol.GetProp("ud2_original_vina_affinity_score") == "-3"
        assert mol.GetProp("ud2_original_vina_binding_free_energy") == "-3"
        assert mol.GetProp("ud2_original_vina_torsion_number_energy") == "1"
    assert [p.read_bytes() for p in (first, second)] == initial


@pytest.mark.parametrize("x,box,reason", [(3, 0, ""), (.5, 0, "no_geometry"),
                                          (3.5001, 0, "no_geometry"), (3, .001, "positive_box_only")])
def test_no_fallback_and_coincident_outputs(args, x, box, reason):
    text = "".join(pose(i, x=x, box=box) for i in range(10))
    text = text.replace(">  <ud2_molecule_name>\ntitle\n\n", "").replace(">  <ud2_bias_energy>\n0\n\n", "")
    args["poses"][0].write_text(text)
    select_poses(**args)
    out = args["output_dir"]
    row = result(out)
    assert row["id"] == "title" and row["best_rank"] == "1" and row["miss_reason"] == reason
    assert row["qualified_rank"] == ("" if reason else "1")
    best = (out / "best_vina.sdf").read_text()
    assert "ud2_bias_energy" not in best
    assert (out / "qualified.sdf").read_text() == ("" if reason else best)
    with pytest.raises(FileExistsError):
        select_poses(**args)


@pytest.mark.parametrize("last,reason", [
    ("", "Expected 10"), (pose(8), "duplicate"), (pose(10), "Invalid"),
    (pose(9, score=float("nan")), "Nonfinite"), (pose(9, bias=float("inf")), "Nonfinite"),
    (pose(9, x=float("nan")), "Nonfinite"), (pose(9).replace("title", "wrong"), "Unknown ligand"),
    (pose(9).replace(" O ", " N "), "changed"), (pose(9)[:-6], "unterminated"),
], ids=["missing", "duplicate", "range", "nan", "inf", "xyz", "name", "graph", "truncated"])
def test_invalid_records_abort_before_writing(args, last, reason):
    args["poses"][0].write_text("".join(pose(i) for i in range(9)) + last)
    with pytest.raises(ValueError, match=reason):
        select_poses(**args)
    assert not args["output_dir"].exists()


def test_missing_or_unbonded_hydrogen(args):
    with closing(sqlite3.connect(args["receptor_dms"])) as db:
        db.executescript("DELETE FROM bond;")
    with pytest.raises(ValueError, match="bonded donor pair"):
        select_poses(**args)


@pytest.mark.parametrize("change,reason", [
    ("DELETE FROM ud2_sdf_properties", "Missing"),
    ("INSERT INTO ud2_sdf_properties VALUES (7,'source','other')", "ambiguous"),
    ("DELETE FROM bond", "connectivity"),
    ("UPDATE particle SET anum=7 WHERE id=1", "atom order"),
])
def test_rejects_wrong_ligand_dms(args, change, reason):
    args["poses"][0].write_text("".join(pose(i) for i in range(10)))
    with closing(sqlite3.connect(args["ligand_dms"])) as db:
        db.executescript(change)
    with pytest.raises(ValueError, match=reason):
        select_poses(**args, id_property="source")
    assert not args["output_dir"].exists()


def test_auto_donor_uses_all_bonded_h_and_matches_candidate_ids(args):
    with closing(sqlite3.connect(args["receptor_dms"])) as db:
        db.executescript("""
            UPDATE particle SET x=-1 WHERE id=8;
            INSERT INTO particle VALUES (12,'A',12,'SER','HG2',1,1,0,0);
            INSERT INTO bond VALUES (4,12);
        """)
    with closing(sqlite3.connect(args["ligand_dms"])) as db:
        db.executescript("CREATE TABLE ud2_hbond_acceptor(atom_id INTEGER PRIMARY KEY);"
                         "INSERT INTO ud2_hbond_acceptor VALUES(1);")
    args["poses"][0].write_text("".join(pose(i) for i in range(10)))
    args["donor"] = "A:12:SER:OG"
    select_poses(**args, candidate_dms=args["ligand_dms"])
    row = result(args["output_dir"])
    assert (row["donor_index"], row["hydrogen_index"], row["acceptor_index"]) == ("4", "12", "1")
    args["output_dir"] = args["output_dir"].with_name("auto")
    select_poses(**args)
    assert result(args["output_dir"]) == row
    with closing(sqlite3.connect(args["ligand_dms"])) as db:
        db.execute("DELETE FROM ud2_hbond_acceptor")
        db.commit()
    args["output_dir"] = args["output_dir"].with_name("empty")
    select_poses(**args)
    assert not result(args["output_dir"])["qualified_rank"]
    args["donor"] += ":HG"
    args["output_dir"] = args["output_dir"].with_name("fixed")
    select_poses(**args)
    assert result(args["output_dir"])["miss_reason"] == "no_geometry"


def test_acceptor_identifies_actual_ligand_h_and_rejects_box(args):
    with closing(sqlite3.connect(args["ligand_dms"])) as db:
        db.executescript("""
            UPDATE particle SET anum=7 WHERE id=0;
            UPDATE particle SET anum=6 WHERE id=1;
            CREATE TABLE ud2_hbond_donor(atom_id INTEGER PRIMARY KEY);
            INSERT INTO ud2_hbond_donor VALUES(0);
        """)

    def amine(index, score=-5, box=0, close=False):
        lines = pose(index, score=score, box=box).splitlines()
        # N at x=3.0, one H points away and the other can point directly at the acceptor.
        for i, (el, x, y) in enumerate([("N", 3, 0), ("C", 3, -1.4), ("H", 3, 1),
                                       ("H", 2 if close else 4, 0)]):
            lines[4+i] = f"{x:10.4f}{y:10.4f}{0:10.4f} {el}   0  0  0"
        lines[8] = "  1  2  1  0"
        return "\n".join(lines) + "\n"

    args["poses"][0].write_text(amine(0, -12) + amine(1, -10, 1, True) + amine(2, -9, 0, True) +
                                 "".join(amine(i) for i in range(3, 10)))
    args.pop("donor")
    select_poses(**args, acceptor="A:12:SER:OG")
    row = result(args["output_dir"])
    assert (row["best_rank"], row["qualified_rank"]) == ("1", "3")
    assert (row["donor_index"], row["hydrogen_index"], row["acceptor_index"]) == ("0", "3", "4")
    assert [float(row[k]) for k in ("da_A", "ha_A", "dha_deg")] == [3, 2, 180]
    assert float(row["qualified_affinity"]) == pytest.approx(-6 / (1 + .05846 * 2))


def test_invalid_sites_and_missing_mapping(args):
    with pytest.raises(ValueError, match="exactly one"):
        select_poses(**args, acceptor="A:12:SER:OG")
    with pytest.raises(sqlite3.OperationalError, match="ud2_hbond_acceptor"):
        select_poses(**args, candidate_dms=args["ligand_dms"])
    with closing(sqlite3.connect(args["receptor_dms"])) as db:
        db.executescript("INSERT INTO particle VALUES (12,'A',12,'SER','OG',8,2,0,0);")
    with pytest.raises(ValueError, match="ambiguous"):
        select_poses(**args)


@pytest.fixture
def multi(args):
    args.pop("donor")
    args["sites_yaml"] = args["output_dir"].with_name("job.yaml")
    args["sites_yaml"].write_text(
        "bias:\n  type: receptor_hbond\n  sites:\n    - donor: A:12:SER:OG\n    - acceptor: A:14:ASN:OD1\n")
    with closing(sqlite3.connect(args["receptor_dms"])) as db:
        db.executescript("INSERT INTO particle VALUES (15,'A',14,'ASN','OD1',8,2.5,3,0);")
    with closing(sqlite3.connect(args["ligand_dms"])) as db:
        db.executescript("UPDATE particle SET anum=7 WHERE id=0;")
    args["candidate_dms"] = args["ligand_dms"].with_name("mapped.dms")
    args["candidate_dms"].write_bytes(args["ligand_dms"].read_bytes())
    with closing(sqlite3.connect(args["candidate_dms"])) as db:
        db.executescript("""
            CREATE TABLE ud2_hbond_acceptor(atom_id INTEGER PRIMARY KEY);
            INSERT INTO ud2_hbond_acceptor VALUES (0),(1);
            CREATE TABLE ud2_hbond_donor(atom_id INTEGER PRIMARY KEY);
            INSERT INTO ud2_hbond_donor VALUES (0);
        """)
    return args


def mixed_pose(i, *, forward=True, reverse=True, box=0):
    # N0 can use its H2 for OD1 and is also closer to OG than O1.
    # A two-contact assignment has to reassign OG to O1.
    lines = pose(i, score=-20+i, box=box).splitlines()
    points = [("N", 2.5, 0), ("O", 3.5 if forward else 4, 0),
              ("H", 2.5 if reverse else 1.5, 1 if reverse else 0), ("H", 2.5, -1)]
    for k, (el, x, y) in enumerate(points):
        lines[4+k] = f"{x:10.4f}{y:10.4f}{0:10.4f} {el}   0  0  0"
    lines[8] = "  1  2  1  0"
    return "\n".join(lines) + "\n"


def test_sites_yaml_distinct_partners_and_positive_box(multi):
    multi["poses"][0].write_text(mixed_pose(0, forward=False) + mixed_pose(1, reverse=False) +
                                 mixed_pose(2, box=.01) + "".join(mixed_pose(i) for i in range(3, 10)))
    main([item for key, value in multi.items()
          for item in ("--" + key.replace("_", "-"), str(value[0] if key == "poses" else value))])
    row = result(multi["output_dir"])
    assert (row["eligible"], row["best_rank"], row["qualified_rank"]) == ("1", "1", "4")
    assert (row["required_contacts"], row["best_contacts"], row["qualified_contacts"]) == ("2", "1", "2")
    pairs = json.loads(row["qualified_contacts_json"])
    assert [(h["site"], h["ligand_index"], h["donor_index"], h["hydrogen_index"], h["acceptor_index"])
            for h in pairs] == [(1, 1, 4, 8, 1), (2, 0, 0, 2, 15)]
    assert [h["dha_deg"] for h in pairs] == [180, 180]
    assert float(row["qualified_affinity"]) == pytest.approx(-6 / (1 + .05846 * 2))
    assert row["best_original_affinity"] == "-3.0"


@pytest.mark.parametrize("aggregation", ["sum", "max"])
def test_aggregation_does_not_relax_default_contact_count(multi, aggregation):
    with multi["sites_yaml"].open("a") as file:
        file.write(f"  aggregation: {aggregation}\n")
    multi["poses"][0].write_text("".join(mixed_pose(i, reverse=False) for i in range(10)))
    select_poses(**multi)
    row = result(multi["output_dir"])
    assert (row["required_contacts"], row["best_contacts"], row["qualified_rank"]) == ("2", "1", "")


def test_sites_do_not_mix_poses_or_reuse_partner(multi):
    with closing(sqlite3.connect(multi["candidate_dms"])) as db:
        db.executescript("DELETE FROM ud2_hbond_acceptor WHERE atom_id=0;")
    multi["poses"][0].write_text("".join(mixed_pose(i, forward=i % 2, reverse=not i % 2) for i in range(10)))
    select_poses(**multi)
    row = result(multi["output_dir"])
    assert row["eligible"] == "1" and not row["qualified_rank"]
    with closing(sqlite3.connect(multi["candidate_dms"])) as db:
        db.executescript("UPDATE ud2_hbond_acceptor SET atom_id=0;")
    multi["poses"][0].write_text("".join(mixed_pose(i) for i in range(10)))
    multi["output_dir"] = multi["output_dir"].with_name("same_atom")
    select_poses(**multi)
    row = result(multi["output_dir"])
    assert row["eligible"] == "0" and not row["qualified_rank"]
    with multi["sites_yaml"].open("a") as file:
        file.write("  min_contacts: 1\n  aggregation: max\n")
    multi["output_dir"] = multi["output_dir"].with_name("one_match")
    select_poses(**multi)
    row = result(multi["output_dir"])
    assert row["eligible"] == "1" and row["qualified_rank"] == "1"


@pytest.mark.parametrize("spec,table", [
    ("donor: A:12:SER:OG:HG", "ud2_hbond_donor"),
    ("acceptor: A:14:ASN:OD1", "ud2_hbond_acceptor"),
])
def test_sites_require_only_relevant_tables(multi, spec, table):
    with closing(sqlite3.connect(multi["candidate_dms"])) as db:
        db.executescript(f"DROP TABLE {table};")
    multi["poses"][0].write_text("".join(mixed_pose(i) for i in range(10)))
    with pytest.raises(sqlite3.OperationalError, match=table):
        select_poses(**multi)
    multi["sites_yaml"].write_text(f"bias:\n  sites:\n    - {spec}\n")
    select_poses(**multi)
    assert result(multi["output_dir"])["qualified_rank"] == "1"


@pytest.mark.parametrize("bias", [
    "sites: []", "sites: [wrong]", "sites: [{bad: 'A:12:SER:OG'}]",
    "sites: [{donor: A:12:SER:OG, acceptor: A:14:ASN:OD1}]",
    "sites: [{donor: A:12:SER:OG, donor: A:12:SER:OG:HG}]",
    "sites: [{donor: A:99999999999999999999:SER:OG}]",
    "sites: [{donor: A:12:SER:OG}, {donor: A:12:SER:OG:HG}]",
    "sites: [{donor: A:12:SER:OG}]\n  donor: A:12:SER:OG",
    "sites: [{donor: A:12:SER:OG}]\n  aggregation: mean",
    *["sites: [{donor: A:12:SER:OG}]\n  min_contacts: " + n for n in ("2", "0", "true", "1.0")],
    "sites:\n" + "    - donor: A:12:SER:OG\n" * 9,
])
def test_invalid_sites_yaml(multi, bias):
    multi["sites_yaml"].write_text("bias:\n  " + bias + "\n")
    with pytest.raises(ValueError):
        select_poses(**multi)
    assert not multi["output_dir"].exists()
