#include "io/pm1_saves.h"
#include "io/files.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
    const fs::path root = (argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path()) /
        ("pm1-format-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    const fs::path owl = root / "p1-37";
    // zlib.crc32(struct.pack('<Q', 3)) = 0xebadd88a; v1 lacks a B2 field.
    const std::string seed = "OWL P1 1 N=1*2^37-1 B1=3 k=1 bits=9 err=2 time=3.25\n" +
        std::string("\x8a\xd8\xad\xeb\x03\x00\x00\x00\x00\x00\x00\x00", 12);
    ecm_io::write_atomic(owl / "37-000000001.p1", seed);
    auto loaded = ecm_pm1::load_owl(root, 37, 3, 9);
    require(loaded && loaded->k == 1 && loaded->residue == std::vector<uint32_t>{3, 0} &&
            loaded->errors == 2 && loaded->seconds == 3.25, "v1 import failed");
    // 3^444 mod M37 = 77413221271, gcd(x-1,M37) = 223.
    const ecm_pm1::OwlSave final{9, 2, 4.5, {0x06300397, 0x12}};
    ecm_pm1::write_owl(root, 37, 3, 17, 9, final);
    const fs::path latest = owl / "37-000000009.p1";
    const std::string v2 = ecm_io::read_file(latest);
    require(v2 == "OWL P1 2 N=1*2^37-1 B1=3 B2=17 k=9 bits=9 err=2 time=4.500000\n" +
        std::string("\x05\x15\xa5\x00\x97\x03\x30\x06\x12\x00\x00\x00", 12), "v2 layout/CRC");
    loaded = ecm_pm1::load_owl(root, 37, 3, 9);
    require(loaded && loaded->k == 9 && loaded->residue == final.residue, "v2 import failed");
    auto damaged = v2;
    damaged.back() ^= 1;
    ecm_io::write_atomic(latest, damaged);
    loaded = ecm_pm1::load_owl(root, 37, 3, 9);
    require(loaded && loaded->k == 1, "damaged checkpoint did not fall back");
    require(!ecm_pm1::load_owl(root, 37, 7, 9), "resumed a different B1");
    const fs::path foreign = owl / "37-000000002.p1";
    const auto seed_body = seed.substr(seed.find('\n') + 1);
    ecm_io::write_atomic(foreign, "OWL P1 1 N=1*2^37-1 B1=7 k=2 bits=9 err=0 time=0.0\n" + seed_body);
    ecm_pm1::write_owl(root, 37, 3, 17, 9, final, 0);
    require(!fs::exists(owl / "37-000000001.p1") && fs::exists(foreign) && fs::exists(latest),
            "checkpoint rotation must preserve other assignments");

    const fs::path save = ecm_pm1::write_prime95(root, 37, 3, final.residue);
    require(save.filename() == "m0000037", "wrong Prime95 filename");
    const std::string prime95 = ecm_io::read_file(save);
    // Independent byte fixture from struct.pack('<IIdIIi12sdIIQQII2I', ...).
    const unsigned char expected[] = {
        0x4b,0x39,0x7a,0x31, 8,0,0,0, 0,0,0,0,0,0,0xf0,0x3f, 2,0,0,0, 37,0,0,0,
        255,255,255,255, 'S','5',0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0xf0,0x3f,
        0xb9,3,0x30,6, 5,0,0,0, 3,0,0,0,0,0,0,0, 3,0,0,0,0,0,0,0, 1,0,0,0,
        2,0,0,0, 0x97,3,0x30,6, 0x12,0,0,0};
    require(prime95 == std::string(reinterpret_cast<const char*>(expected), sizeof(expected)),
            "Prime95 header, giant or checksum differs");
    require(ecm_pm1::write_prime95(root, 37, 3, final.residue) == save, "retry failed");
    bool conflict = false;
    try { ecm_pm1::write_prime95(root, 37, 5, final.residue); }
    catch (const std::runtime_error&) { conflict = true; }
    require(conflict && ecm_io::read_file(save) == prime95, "overwrote a different Prime95 save");

    // Full Prime95 v8 state round-trips: MIDSTAGE, STAGE2 (polymult), GCD, DONE(c_done>b1) + MOREINFOJSONDATA + .bu fallback.
    const std::vector<uint32_t> invx_words{0x12345679u, 0x05u};
    const std::vector<uint32_t> gg_words{0x06300396u, 0x12u};
    {
        ecm_pm1::Prime95Save mid;
        mid.state = ecm_pm1::Prime95State::Midstage;
        mid.b1 = 500;
        mid.c_done = 500;
        mid.residue = final.residue;
        mid.invx = invx_words;
        mid.gg = gg_words;
        mid.stage_label = "S2";
        mid.pct_complete = 0.0;
        mid.more_info_json = "{\"test\":\"mid\"}";
        const fs::path mid_path = root / "mid" / ecm_pm1::prime95_name(37);
        ecm_pm1::write_prime95_state(mid_path, 37, mid, false);
        const auto got = ecm_pm1::load_prime95_full(mid_path, 37);
        require(got && got->state == ecm_pm1::Prime95State::Midstage && got->b1 == 500 &&
                got->c_done == 500 && got->residue == final.residue && got->invx == invx_words &&
                got->gg == gg_words && got->more_info_json == mid.more_info_json,
                "MIDSTAGE round-trip failed");
    }
    {
        ecm_pm1::Prime95Save s2;
        s2.state = ecm_pm1::Prime95State::Stage2;
        s2.stage2_type = ecm_pm1::Prime95Stage2Type::Polymult;
        s2.b1 = 500;
        s2.c_done = 500;
        s2.interim_c = 10000;
        s2.d = 210;
        s2.numrels = 24;
        s2.b2_start = 840;
        s2.num_d_sections = 44;
        s2.d_section = 16;
        s2.first_relocatable = 500;
        s2.last_relocatable = 840;
        s2.required_missing = 11;
        s2.pct_complete = 0.36;
        s2.stage_label = "S2";
        s2.residue = final.residue;
        s2.invx = invx_words;
        s2.gg = gg_words;
        s2.more_info_json = "{\"stage\":\"2\"}";
        const fs::path s2_path = root / "s2" / ecm_pm1::prime95_name(37);
        ecm_pm1::write_prime95_state(s2_path, 37, s2, true);
        const auto got = ecm_pm1::load_prime95(s2_path, 37);
        require(got && got->state == ecm_pm1::Prime95State::Stage2 &&
                got->stage2_type == ecm_pm1::Prime95Stage2Type::Polymult &&
                got->d == 210 && got->numrels == 24 && got->b2_start == 840 &&
                got->num_d_sections == 44 && got->d_section == 16 && got->required_missing == 11 &&
                got->invx == invx_words && got->gg == gg_words && got->more_info_json == s2.more_info_json,
                "STAGE2 polymult round-trip failed");

        // Update once more to populate .bu backup, then corrupt primary and verify fallback.
        s2.d_section = 32;
        ecm_pm1::write_prime95_state(s2_path, 37, s2, true);
        auto raw = ecm_io::read_file(s2_path);
        raw[60] ^= 0x55;
        ecm_io::write_atomic(s2_path, raw);
        const auto recovered = ecm_pm1::load_prime95_full(s2_path, 37, true);
        require(recovered && recovered->d_section == 16, "Prime95 .bu fallback failed");
    }
    {
        // Synthetic Prime95 v8 STAGE2 PAIRING save with relp_sets[32] and pairmap bytes (byte-summed).
        std::string body;
        uint32_t sum = 0;
        auto put_u32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) body.push_back(char((v >> (8 * i)) & 0xff));
            sum += v;
        };
        auto put_u64 = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) body.push_back(char((v >> (8 * i)) & 0xff));
            sum += uint32_t((v >> 32) + v);
        };
        auto put_bytes = [&](const void* ptr, size_t n) {
            const auto* p = static_cast<const unsigned char*>(ptr);
            body.append(reinterpret_cast<const char*>(p), n);
            for (size_t i = 0; i < n; ++i) sum += uint32_t(p[i]);
        };
        auto put_giant = [&](const std::vector<uint32_t>& words) {
            uint32_t used = uint32_t(words.size());
            while (used > 0 && words[used - 1] == 0) --used;
            put_u32(used);
            sum += used;
            for (uint32_t i = 0; i < used; ++i) put_u32(words[i]);
        };
        put_u32(3); // PM1_STATE_STAGE2
        put_u64(500); put_u64(500); put_u64(50000);
        put_u32(0); // PM1_STAGE2_PAIRING
        put_u32(210); put_u32(24);
        put_u64(105); put_u64(240); put_u64(50);
        put_u64(500); put_u64(500);
        put_u32(100); put_u32(96); put_u64(240); put_u32(3);
        int16_t relp_sets[32]{};
        relp_sets[0] = 4; relp_sets[3] = 0; relp_sets[4] = 1; relp_sets[5] = 3; relp_sets[6] = 7;
        put_bytes(relp_sets, sizeof(relp_sets));
        const unsigned char pairmap[5] = {1, 2, 3, 4, 5};
        put_u64(sizeof(pairmap));
        put_bytes(pairmap, sizeof(pairmap));
        put_u32(1); put_giant(final.residue);
        put_giant(invx_words);
        put_u32(1); put_giant(gg_words);

        std::string hdr;
        auto h_u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) hdr.push_back(char((v >> (8 * i)) & 0xff)); };
        auto h_u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) hdr.push_back(char((v >> (8 * i)) & 0xff)); };
        h_u32(0x317a394bu); h_u32(8u); h_u64(0x3ff0000000000000ULL);
        h_u32(2u); h_u32(37u); h_u32(UINT32_MAX);
        hdr.append("S2", 2); hdr.append(10, '\0');
        h_u64(0x3fc999999999999aULL); // 0.2
        h_u32(sum);
        const fs::path pair_path = root / "pair" / ecm_pm1::prime95_name(37);
        fs::create_directories(pair_path.parent_path());
        ecm_io::write_atomic(pair_path, hdr + body);
        const auto got = ecm_pm1::load_prime95_full(pair_path, 37);
        require(got && got->state == ecm_pm1::Prime95State::Stage2 &&
                got->stage2_type == ecm_pm1::Prime95Stage2Type::Pairing &&
                got->pairing_max_relp_set == 7 && got->d_section == 50 &&
                got->invx == invx_words && got->gg == gg_words,
                "STAGE2 pairing import/checksum failed");
    }
    {
        // Discovery priority: /pm1/M{p}-B1-{max} > root > /pm1/.
        const fs::path disc = root / "discover";
        ecm_pm1::write_prime95(disc, 37, 200, final.residue);
        ecm_pm1::write_prime95(disc / "pm1", 37, 300, final.residue);
        ecm_pm1::write_prime95(disc / "pm1" / "M37-B1-100", 37, 100, final.residue);
        ecm_pm1::write_prime95(disc / "pm1" / "M37-B1-500", 37, 500, final.residue);
        auto d1 = ecm_pm1::discover_prime95_stage2_save(disc, 37);
        require(d1 && d1->from_pm1_subdir && d1->save.b1 == 500, "should prefer largest B1 under /pm1/M{p}-B1-*");
        fs::remove_all(disc / "pm1" / "M37-B1-500");
        fs::remove_all(disc / "pm1" / "M37-B1-100");
        auto d2 = ecm_pm1::discover_prime95_stage2_save(disc, 37);
        require(d2 && !d2->from_pm1_subdir && d2->save.b1 == 200, "should fall back to root before /pm1/");
        fs::remove(disc / ecm_pm1::prime95_name(37));
        auto d3 = ecm_pm1::discover_prime95_stage2_save(disc, 37);
        require(d3 && !d3->from_pm1_subdir && d3->save.b1 == 300, "should fall back to /pm1/");
    }

    std::cout << "P-1 save formats OK: " << root << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
