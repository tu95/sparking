# ConnectX-7 Hardware ASIC Hairpin (`DSGB10_RING_DIRECT=3`)

On a switchless 4× DGX Spark ring, adjacent ranks (`0↔1`, `1↔2`, `2↔3`, `3↔0`) communicate in 1 direct hop over 200G RoCEv2, while opposite ranks (`0↔2` and `1↔3`) normally require a CPU relay hop through an intermediate Spark.

This repo's hardware hairpin kit eliminates the CPU relay completely using ConnectX-7 hardware flow steering + ASIC hairpin queues — **100% bit-exact lossless**, achieving **2.30 µs 2-hop RDMA latency**, **13.0 GB/s per domain**, and **0 drops / 0 software packets** across 4.14 TB of production traffic.

## How It Works

1. **Sender NIC (`networking/cx7_tx_tag.c`):** Installs persistent `MLX5DV_FLOW_TABLE_TYPE_RDMA_TX` rules per `(ib_dev, opposite_rank_ip)` that rewrite outer EtherType `0x0800 → 0x88b5` on outgoing RoCEv2 (`UDP/4791`) packets destined for the opposite rank.
2. **Transit NIC (`networking/setup-nic-hairpin.sh`):** Because EtherType is `0x88b5` (not `0x0800`), the intermediate ConnectX-7 bypasses local RDMA RX steering, matches a hardware-offloaded `tc flower protocol 0x88b5 skip_sw` filter, restores EtherType `0x0800` + rewrites source/destination MACs via `pedit` in silicon, and redirects via an `8192`-deep hardware hairpin queue (`mirred egress redirect`) directly out the sibling port — never touching host DRAM or CPU.
3. **Receiver NIC:** Receives a standard `0x0800` RoCEv2 packet directly into its opposite-rank Queue Pair.

### Symmetric Domain Split (`DSGB10_RING_DIRECT=3` + `DSGB10_RING_RSBAL=1`)

- **Domain 0 (`enp1s0f0np0 ↔ enp1s0f1np1`):**
  - `rank 0 ↔ rank 2` hairpinned in hardware on **rank 1**
  - `rank 1 ↔ rank 3` hairpinned in hardware on **rank 2**
- **Domain 1 (`enP2p1s0f0np0 ↔ enP2p1s0f1np1`):**
  - `rank 0 ↔ rank 2` hairpinned in hardware on **rank 3**
  - `rank 1 ↔ rank 3` hairpinned in hardware on **rank 0**

Every node hairpins exactly one opposite-rank pair on one domain, keeping all 4 NICs balanced.

## Setup

1. Ensure `./build.sh` compiled `networking/cx7_tx_tag` (requires `libibverbs-dev` and `libmlx5-dev`).
2. Auto-discover all 16 MACs & ring IPs from `fleet.conf`:
   ```bash
   bash networking/generate-hairpin-conf.sh ./fleet.conf
   ```
3. Copy `networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag}` to `/opt/dsgb10-hairpin/` (or `~/dsgb10/`) on **all 4 Sparks**.
4. Bring hairpin UP on **all 4 Sparks** (with Pico stopped):
   ```bash
   sudo bash /opt/dsgb10-hairpin/setup-nic-hairpin.sh up
   sudo bash /opt/dsgb10-hairpin/setup-nic-hairpin.sh status
   ```
5. Verify direct opposite-rank RDMA with Pico's `ring_test`:
   ```bash
   cd ds41f-4xgx10-switchless
   DSGB10_RING_DIRECT=3 DSGB10_RING_RSBAL=1 FLEET=../fleet.conf \
     engine/comm/run4.sh engine/build/comm/ring_test
   ```
6. Optional: persist across reboots with systemd on all 4 Sparks:
   ```bash
   sudo cp networking/cx7-hairpin.service /etc/systemd/system/cx7-hairpin.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now cx7-hairpin.service
   ```

## Teardown / Rollback

Reversible anytime with zero reboot:
```bash
sudo bash /opt/dsgb10-hairpin/setup-nic-hairpin.sh down
```
Set `USE_HAIRPIN=0` in `.env` to fall back to standard CPU-relay ring communication.
