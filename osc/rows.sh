# row name -> train.py attention overrides (NAPE everywhere via config/lm_stieltjes.py unless _rope_rN/_lerope_rN)
# Grammar:  <base>[_zi][_xs | _rope_r<N> | _lerope_r<N>][_qkn]
#   base: softmax | softmax_as | ssmax | adatemp | entmax | asentmax | [as][w]stieltjes[_q<Q>][_d<D>]
#   ssmax = softmax with the SSMax temperature on the NoPE heads (attn_scale=ssmax: q * s_h * log(pos+2))
#   adatemp = adaptive-temperature softmax (arXiv 2410.01104) on the NoPE heads (attn_scale=adatemp)
#   as  = adaptive scale (attn_scale=as);  _zi = zero-init the scale (eps 0.05; all AS rows so far use it)
#   w   = windowed Stieltjes; _q<Q> default 4; _d<D> default 2 for windowed, dense otherwise
#   _xs = exponential (original ALiBi) NAPE slopes instead of the synthetic-task 1/h slopes
#   _rope_r<N> / _lerope_r<N> = RoPE / LeRoPE on the first N heads, NoPE on the remaining heads
#   _qkn = per-head RMSNorm on Q and K (passed via --attn_scale=qkn or --attn_scale=as_qkn)
row_args() {
  local name=$1 out="" xs="" zi="" pe="" qkn=0
  if [[ $name == *_qkn ]]; then
    qkn=1
    name=${name%_qkn}
  fi
  if [[ $name =~ ^(.+)_((le)?rope_r([0-9]+))$ ]]; then
    name=${BASH_REMATCH[1]}
    pe=" --pos_emb=${BASH_REMATCH[2]}"
  elif [[ $name == *_xs ]]; then
    xs=" --nape_slope_type=exp"
    name=${name%_xs}
  fi
  [[ $name == *_zi ]] && { zi=" --attn_scale_zero_init=0.05"; name=${name%_zi}; }
  case $name in
    softmax)     out="--attn_type=softmax" ;;
    softmax_as)  out="--attn_type=softmax --attn_scale=as" ;;
    ssmax)       out="--attn_type=softmax --attn_scale=ssmax" ;;
    adatemp)     out="--attn_type=softmax --attn_scale=adatemp" ;;
    entmax)      out="--attn_type=entmax --entmax_alpha=1.5" ;;
    asentmax)    out="--attn_type=entmax --entmax_alpha=1.5 --attn_scale=as" ;;
    *)
      if [[ $name =~ ^(as)?(w)?stieltjes(_q([0-9.]+))?(_d([0-9.]+))?$ ]]; then
        local as=${BASH_REMATCH[1]} w=${BASH_REMATCH[2]} q=${BASH_REMATCH[4]:-4} d=${BASH_REMATCH[6]}
        # configurator.py asserts type(value) == type(default) (float): always emit a decimal point
        [[ $q == *.* ]] || q="$q.0"; [ -n "$d" ] && { [[ $d == *.* ]] || d="$d.0"; }
        out="--attn_type=stieltjes --stieltjes_q=$q"
        if [ -n "$w" ]; then out="$out --stieltjes_window=${d:-2.0}"; elif [ -n "$d" ]; then echo "dense row with _d" >&2; return 1; fi
        [ -n "$as" ] && out="$out --attn_scale=as"
      else
        echo "unknown row $1" >&2; return 1
      fi ;;
  esac
  if [ "$qkn" = 1 ]; then
    if [[ $out =~ --attn_scale=([a-z]+) ]]; then
      local mode=${BASH_REMATCH[1]}
      out=${out/--attn_scale=$mode/--attn_scale=${mode}_qkn}
    else
      out="$out --attn_scale=qkn"
    fi
  fi
  echo "$out$zi$xs$pe"
}
is_stieltjes() { [[ $1 == *stieltjes* ]]; }
