#!/usr/bin/env bash
set -euo pipefail

# Overnight 8h R48 Z[1/2] search orchestrator for `recta` with full Visualis archive metadata.
# Block A (~3h 18m): rectangular CoB via --ambient (target: beat C = 5.66667).
# Block B (~4h 40m): square d=16 via --bp-mode + opt polish (target: beat CORE = 169).

ROOT_DIR="${ROOT_DIR:-/home/user/DEV/recta}"
BIN="${BIN:-${ROOT_DIR}/target/release/recta}"
REF_DIR="${REF_DIR:-/tmp/plinopt-ref/data}"
CAMP_DIR="${CAMP_DIR:-/tmp/recta-campaign/4x4}"
VISUALIS_SPOOL="${VISUALIS_SPOOL:-/home/user/.local/share/visualis/spool}"

THREADS="${THREADS:-16}"
PIN="${PIN:-physical}"
SEED_BASE="${SEED_BASE:-20261224}"

# Time budgets in seconds (~8h total by default).
SCOUT_S="${SCOUT_S:-300}"           # 5 min per (scheme, d) on L (12 runs = 1h 00m)
RECT_DEEP_S="${RECT_DEEP_S:-1200}"  # 20 min per deep L/R leg (6 runs = 2h 00m)
RECT_P_S="${RECT_P_S:-360}"         # 6 min for P at d=32 (3 runs = 18m)
SQ_COB_S="${SQ_COB_S:-1320}"        # 22 min per square d=16 leg (12 runs = 4h 24m)
OPT_TRIALS="${OPT_TRIALS:-1500000}" # ~15 min total across 12 legs

RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-/tmp/recta-night-${RUN_ID}}"
LOG_DIR="${OUT_DIR}/logs"
CKPT_DIR="${OUT_DIR}/ckpt"
SCOREBOARD="${OUT_DIR}/scoreboard.tsv"
SUMMARY="${OUT_DIR}/summary.txt"

SESSION_ID="${SESSION_ID:-night-r48-${RUN_ID}}"
SESSION_TITLE="${SESSION_TITLE:-Night R48 Z[1/2] Hunt (8h)}"

mkdir -p "${LOG_DIR}" "${CKPT_DIR}"

if [[ ! -x "${BIN}" ]]; then
  echo "ERROR: binary not found or not executable: ${BIN}" >&2
  exit 1
fi

printf "timestamp\tblock\tscheme\tleg\td\tmode\tq_raw\tq_eff\tratio\tstatus\tprefix\n" > "${SCOREBOARD}"

on_signal() {
  echo ""
  echo "[$(date +%H:%M:%S)] Signal received, writing final summary to ${SUMMARY}..."
  update_summary || true
  exit 130
}
trap on_signal INT TERM

# Count arithmetic operations (excluding leading unary negation, which is free under allow_row_sign).
count_slp_ops() {
  local slp="$1"
  if [[ ! -f "${slp}" ]]; then
    echo "999999"
    return
  fi
  awk '
    /^[[:space:]]*#/ || !/:=/ { next }
    {
      rhs = $0
      sub(/^.*:=/, "", rhs)
      sub(/;.*$/, "", rhs)
      gsub(/[[:space:]]/, "", rhs)
      sub(/^-/, "", rhs)
      if (rhs ~ /[-+*\/<>]/) ops++
    }
    END { print ops + 0 }
  ' "${slp}"
}

# Exact record-beating raw q target for Visualis TARGET column.
target_q_for_job() {
  local leg="$1" d="$2"
  local rem=$((48 - d))
  if [[ "${d}" -eq 16 ]]; then
    if [[ "${leg}" == "P" ]]; then
      echo "48" # 48 + 32 = 80 (beats current 81)
    else
      echo "43" # beats current 44
    fi
  else
    if [[ "${leg}" == "P" ]]; then
      echo "${rem}" # exact distinct-row floor (16 at d=32 -> 32/16 = 2.000)
    else
      echo "$(((4 * rem - 1) / 3))" # strictly beats 4/3 = 1.33333
    fi
  fi
}

record_result() {
  local block="$1" scheme="$2" leg="$3" d="$4" mode="$5" q_raw="$6" status="$7" prefix="$8"
  local rem=$((48 - d))
  local q_eff="${q_raw}"
  if [[ "${leg}" == "P" && "${q_raw}" -lt 999999 ]]; then
    q_eff=$((q_raw + rem))
  fi
  local ratio="NA"
  if [[ "${q_raw}" -lt 999999 && "${rem}" -gt 0 ]]; then
    ratio="$(awk -v q="${q_eff}" -v r="${rem}" 'BEGIN { printf "%.5f", q / r }')"
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$(date +%H:%M:%S)" "${block}" "${scheme}" "${leg}" "${d}" "${mode}" \
    "${q_raw}" "${q_eff}" "${ratio}" "${status}" "${prefix}" >> "${SCOREBOARD}"
  update_summary
}

update_summary() {
  awk -F'\t' '
    NR == 1 { next }
    $7 + 0 >= 999999 { next }
    {
      scheme = $3; leg = $4; d = $5 + 0; qeff = $8 + 0; ratio = $9 + 0.0
      if (d == 16) {
        k = scheme SUBSEP leg
        if (!(k in sq_q) || qeff < sq_q[k]) {
          sq_q[k] = qeff
          sq_src[k] = $11
        }
        sq_schemes[scheme] = 1
      } else {
        k = scheme SUBSEP leg
        if (!(k in rect_r) || ratio < rect_r[k]) {
          rect_r[k] = ratio
          rect_d[k] = d
          rect_q[k] = qeff
          rect_src[k] = $11
        }
        rect_schemes[scheme] = 1
      }
    }
    END {
      print "=== NIGHT R48 Z[1/2] SUMMARY ==="
      print "Baselines:"
      print "  AlphaEvolve d=16 (171 ops):     C = 6.34375"
      print "  Current square d=16 (169 ops):  C = 6.28125"
      print "  Current rect (18,18,32):        C = 5.66667  (L=40/30, R=40/30, P=32/16)"
      print ""
      print "--- RECTANGULAR (d > 16, best ratio per leg) ---"
      for (s in rect_schemes) {
        rL = ((s SUBSEP "L") in rect_r) ? rect_r[s SUBSEP "L"] : -1
        rR = ((s SUBSEP "R") in rect_r) ? rect_r[s SUBSEP "R"] : -1
        rP = ((s SUBSEP "P") in rect_r) ? rect_r[s SUBSEP "P"] : -1
        dL = ((s SUBSEP "L") in rect_d) ? rect_d[s SUBSEP "L"] : 0
        dR = ((s SUBSEP "R") in rect_d) ? rect_d[s SUBSEP "R"] : 0
        dP = ((s SUBSEP "P") in rect_d) ? rect_d[s SUBSEP "P"] : 0
        qL = ((s SUBSEP "L") in rect_q) ? rect_q[s SUBSEP "L"] : 0
        qR = ((s SUBSEP "R") in rect_q) ? rect_q[s SUBSEP "R"] : 0
        qP = ((s SUBSEP "P") in rect_q) ? rect_q[s SUBSEP "P"] : 0
        if (rL >= 0 && rR >= 0 && rP >= 0) {
          cval = 1.0 + rL + rR + rP
          printf "  %-18s C=%.5f  d=(%d,%d,%d)  q=(%d,%d,%d)  ratios=(%.4f,%.4f,%.4f)\n", \
            s, cval, dL, dR, dP, qL, qR, qP, rL, rR, rP
        } else {
          printf "  %-18s INCOMPLETE  L:d=%d q=%d (%.4f)  R:d=%d q=%d (%.4f)  P:d=%d q=%d (%.4f)\n", \
            s, dL, qL, (rL<0?0:rL), dR, qR, (rR<0?0:rR), dP, qP, (rP<0?0:rP)
        }
      }
      print ""
      print "--- SQUARE (d = 16, best core ops per leg) ---"
      for (s in sq_schemes) {
        qL = ((s SUBSEP "L") in sq_q) ? sq_q[s SUBSEP "L"] : -1
        qR = ((s SUBSEP "R") in sq_q) ? sq_q[s SUBSEP "R"] : -1
        qP = ((s SUBSEP "P") in sq_q) ? sq_q[s SUBSEP "P"] : -1
        if (qL >= 0 && qR >= 0 && qP >= 0) {
          tot = qL + qR + qP
          cval = 1.0 + tot / 32.0
          printf "  %-18s CORE=%d  C=%.5f  split=(%d+%d+%d)\n", s, tot, cval, qL, qR, qP
        } else {
          printf "  %-18s INCOMPLETE  L=%d  R=%d  P=%d\n", s, qL, qR, qP
        }
      }
    }
  ' "${SCOREBOARD}" > "${SUMMARY}"
}

run_cob_job() {
  local block="$1" scheme="$2" leg="$3" mat="$4" d="$5" mode="$6" budget="$7" seed="$8" cob_init="$9" start_q="${10:-}"
  local tag="${block}_${scheme}_${leg}_d${d}_${mode}"
  local exp_id="r48_${RUN_ID}_${tag}"
  local prefix="${CKPT_DIR}/${tag}"
  local logf="${LOG_DIR}/${tag}.log"
  local slp="${prefix}-d${d}ALT.slp"
  local target_q
  target_q="$(target_q_for_job "${leg}" "${d}")"

  local v_title="4x4x4:48 ${scheme} CoB_${leg} (d=${d})"
  local v_group_id="${block}_${scheme}"
  local v_group_title="${scheme} ${block}"
  local v_policy="${leg}-d${d}-${mode}"

  local -a args=(
    cob
    --matrix "${mat}"
    --ring "z[1/2]"
    --d "${d}"
    --threads "${THREADS}"
    --pin "${PIN}"
    --time-budget-s "${budget}"
    --seed "${seed}"
    --visualis-spool "${VISUALIS_SPOOL}"
    --experiment-id "${exp_id}"
    --out-prefix "${prefix}"
  )
  if [[ "${leg}" == "P" ]]; then
    args+=(--transpose)
  fi
  if [[ "${mode}" == "ambient" ]]; then
    args+=(--ambient)
  else
    args+=(--bp-mode)
  fi

  local -a run_args=("${args[@]}")
  local used_init="no"
  if [[ -n "${cob_init}" && -f "${cob_init}" ]]; then
    run_args+=(--cob-init "${cob_init}")
    used_init="yes"
  fi

  echo "[$(date +%H:%M:%S)] START ${tag} (${budget}s, init=${used_init}, target=${target_q})"
  local ok="ok"
  if ! A2_SESSION="${SESSION_ID}" \
       VISUALIS_SESSION_TITLE="${SESSION_TITLE}" \
       VISUALIS_GROUP_ID="${v_group_id}" \
       VISUALIS_GROUP_TITLE="${v_group_title}" \
       VISUALIS_TITLE="${v_title}" \
       VISUALIS_TENSOR="4x4x4:48" \
       VISUALIS_TARGET="${target_q}" \
       VISUALIS_START_Q="${start_q}" \
       VISUALIS_POLICY="${v_policy}" \
       "${BIN}" "${run_args[@]}" > "${logf}" 2>&1; then
    if [[ "${used_init}" == "yes" && ! -f "${slp}" ]]; then
      echo "[$(date +%H:%M:%S)] WARN ${tag}: --cob-init failed, retrying fresh without init"
      if ! A2_SESSION="${SESSION_ID}" \
           VISUALIS_SESSION_TITLE="${SESSION_TITLE}" \
           VISUALIS_GROUP_ID="${v_group_id}" \
           VISUALIS_GROUP_TITLE="${v_group_title}" \
           VISUALIS_TITLE="${v_title}" \
           VISUALIS_TENSOR="4x4x4:48" \
           VISUALIS_TARGET="${target_q}" \
           VISUALIS_START_Q="" \
           VISUALIS_POLICY="${v_policy}" \
           "${BIN}" "${args[@]}" >> "${logf}" 2>&1; then
        ok="fail"
      fi
    else
      ok="fail"
    fi
  fi

  local q_raw
  q_raw="$(count_slp_ops "${slp}")"
  if [[ "${q_raw}" -ge 999999 ]]; then
    ok="no_slp"
  fi
  echo "[$(date +%H:%M:%S)] DONE  ${tag} -> q_raw=${q_raw} (target=${target_q}, ${ok})"
  record_result "${block}" "${scheme}" "${leg}" "${d}" "${mode}" "${q_raw}" "${ok}" "${prefix}"
}

polish_alt_with_opt() {
  local block="$1" scheme="$2" leg="$3" d="$4" prefix="$5" seed="$6"
  local alt_sms="${prefix}-d${d}ALT.sms"
  local alt_slp="${prefix}-d${d}ALT.slp"
  if [[ ! -f "${alt_sms}" || ! -f "${alt_slp}" ]]; then
    return
  fi
  local before_q
  before_q="$(count_slp_ops "${alt_slp}")"
  local target_q
  target_q="$(target_q_for_job "${leg}" "${d}")"
  local pol_slp="${prefix}-d${d}ALT-opt.slp"
  local tag="opt_${scheme}_${leg}_d${d}"
  local exp_id="r48_${RUN_ID}_${tag}"
  local logf="${LOG_DIR}/${tag}.log"

  echo "[$(date +%H:%M:%S)] POLISH ${tag} (before=${before_q}, target=${target_q}, trials=${OPT_TRIALS})"
  if A2_SESSION="${SESSION_ID}" \
     VISUALIS_SESSION_TITLE="${SESSION_TITLE}" \
     VISUALIS_GROUP_ID="${block}_${scheme}" \
     VISUALIS_GROUP_TITLE="${scheme} opt-polish" \
     VISUALIS_TITLE="4x4x4:48 ${scheme} OPT_${leg} (d=${d})" \
     VISUALIS_TENSOR="4x4x4:48" \
     VISUALIS_TARGET="${target_q}" \
     VISUALIS_START_Q="${before_q}" \
     VISUALIS_POLICY="${leg}-d${d}-opt" \
     "${BIN}" opt "${alt_sms}" \
       --ring q \
       --allow-row-sign \
       --threads "${THREADS}" \
       --pin "${PIN}" \
       --trials "${OPT_TRIALS}" \
       --seed "${seed}" \
       --visualis-spool "${VISUALIS_SPOOL}" \
       --experiment-id "${exp_id}" \
       -o "${pol_slp}" > "${logf}" 2>&1; then
    local after_q
    after_q="$(count_slp_ops "${pol_slp}")"
    echo "[$(date +%H:%M:%S)] POLISH ${tag} -> before=${before_q} after=${after_q}"
    if [[ "${after_q}" -lt "${before_q}" ]]; then
      cp "${pol_slp}" "${alt_slp}"
      record_result "${block}" "${scheme}" "${leg}" "${d}" "opt-polish" "${after_q}" "improved" "${prefix}"
    fi
  else
    echo "[$(date +%H:%M:%S)] WARN polish failed for ${tag} (see ${logf})"
  fi
}

pick_best_d_for_scheme() {
  local scheme="$1"
  awk -F'\t' -v s="${scheme}" '
    NR == 1 { next }
    $2 == "A1_scout" && $3 == s && $4 == "L" && $7 + 0 < 999999 {
      r = $9 + 0.0
      if (!found || r < best_r) {
        best_r = r
        best_d = $5
        found = 1
      }
    }
    END { print (found ? best_d : 24) }
  ' "${SCOREBOARD}"
}

echo "============================================================"
echo "Night R48 Z[1/2] Hunt started at $(date)"
echo "Session:    ${SESSION_TITLE} (${SESSION_ID})"
echo "Output dir: ${OUT_DIR}"
echo "Scoreboard: ${SCOREBOARD}"
echo "Summary:    ${SUMMARY}"
echo "============================================================"

# ---------------------------------------------------------------------------
# BLOCK A: Rectangular CoB (d > 16) via --ambient (target: beat C = 5.66667)
# ---------------------------------------------------------------------------
declare -A SCHEME_PREFIX=(
  ["48_201"]="${REF_DIR}/4x4x4_48_201"
  ["48_203"]="${REF_DIR}/4x4x4_48_203"
  ["48_nnz616"]="${REF_DIR}/4x4x4_48_sparse-nnz616"
)

SEED="${SEED_BASE}"

for scheme in 48_201 48_203 48_nnz616; do
  matL="${SCHEME_PREFIX[${scheme}]}_L.sms"
  for d in 20 24 28 32; do
    SEED=$((SEED + 1))
    run_cob_job "A1_scout" "${scheme}" "L" "${matL}" "${d}" "ambient" "${SCOUT_S}" "${SEED}" "" ""
  done
done

for scheme in 48_201 48_203 48_nnz616; do
  best_d="$(pick_best_d_for_scheme "${scheme}")"
  echo "[$(date +%H:%M:%S)] Scheme ${scheme}: winning scout d=${best_d}"

  matL="${SCHEME_PREFIX[${scheme}]}_L.sms"
  matR="${SCHEME_PREFIX[${scheme}]}_R.sms"
  matP="${SCHEME_PREFIX[${scheme}]}_P.sms"
  initL="${CKPT_DIR}/A1_scout_${scheme}_L_d${best_d}_ambient-d${best_d}CoB.sms"
  scout_slp="${CKPT_DIR}/A1_scout_${scheme}_L_d${best_d}_ambient-d${best_d}ALT.slp"
  startL=""
  if [[ -f "${scout_slp}" ]]; then
    startL="$(count_slp_ops "${scout_slp}")"
  fi

  SEED=$((SEED + 1))
  run_cob_job "A2_deep" "${scheme}" "L" "${matL}" "${best_d}" "ambient" "${RECT_DEEP_S}" "${SEED}" "${initL}" "${startL}"
  SEED=$((SEED + 1))
  run_cob_job "A2_deep" "${scheme}" "R" "${matR}" "${best_d}" "ambient" "${RECT_DEEP_S}" "${SEED}" "" ""
  SEED=$((SEED + 1))
  run_cob_job "A2_deep" "${scheme}" "P" "${matP}" "32" "ambient" "${RECT_P_S}" "${SEED}" "" ""
done

# ---------------------------------------------------------------------------
# BLOCK B: Square d = 16 via --bp-mode (unimodular CoB + d2 BP + LNS) + opt polish
# ---------------------------------------------------------------------------
declare -A SQ_MAT_PREFIX=(
  ["48_201"]="${REF_DIR}/4x4x4_48_201"
  ["48_203"]="${REF_DIR}/4x4x4_48_203"
  ["48_nnz616"]="${REF_DIR}/4x4x4_48_sparse-nnz616"
  ["48_acc261"]="${REF_DIR}/4x4x4_48_accurate_261"
)

declare -A SQ_INIT_L=(
  ["48_201"]="${CAMP_DIR}/48-201-l-amb-d16CoB.sms"
  ["48_203"]="${REF_DIR}/4x4x4_48_203-16CoB_L.sms"
  ["48_nnz616"]=""
  ["48_acc261"]="${REF_DIR}/4x4x4_48_accurate_261-16CoB_L.sms"
)

declare -A SQ_INIT_R=(
  ["48_201"]=""
  ["48_203"]="${REF_DIR}/4x4x4_48_203-16CoB_R.sms"
  ["48_nnz616"]=""
  ["48_acc261"]="${REF_DIR}/4x4x4_48_accurate_261-16CoB_R.sms"
)

declare -A SQ_INIT_P=(
  ["48_201"]="${CAMP_DIR}/48-201-pt-bp52-d16CoB.sms"
  ["48_203"]=""
  ["48_nnz616"]=""
  ["48_acc261"]=""
)

for scheme in 48_201 48_203 48_nnz616 48_acc261; do
  SEED=$((SEED + 1))
  run_cob_job "B1_sq16" "${scheme}" "L" "${SQ_MAT_PREFIX[${scheme}]}_L.sms" "16" "bp" "${SQ_COB_S}" "${SEED}" "${SQ_INIT_L[${scheme}]}" ""
  SEED=$((SEED + 1))
  run_cob_job "B1_sq16" "${scheme}" "R" "${SQ_MAT_PREFIX[${scheme}]}_R.sms" "16" "bp" "${SQ_COB_S}" "${SEED}" "${SQ_INIT_R[${scheme}]}" ""
  SEED=$((SEED + 1))
  run_cob_job "B1_sq16" "${scheme}" "P" "${SQ_MAT_PREFIX[${scheme}]}_P.sms" "16" "bp" "${SQ_COB_S}" "${SEED}" "${SQ_INIT_P[${scheme}]}" ""
done

for scheme in 48_201 48_203 48_nnz616 48_acc261; do
  for leg in L R P; do
    SEED=$((SEED + 1))
    polish_alt_with_opt "B2_polish" "${scheme}" "${leg}" "16" "${CKPT_DIR}/B1_sq16_${scheme}_${leg}_d16_bp" "${SEED}"
  done
done

update_summary
echo ""
cat "${SUMMARY}"
echo ""
echo "Finished at $(date). Full results in: ${OUT_DIR}"
