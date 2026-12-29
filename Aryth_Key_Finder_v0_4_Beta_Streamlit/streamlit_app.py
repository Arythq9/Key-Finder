from __future__ import annotations

import gc
from html import escape
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import key_analyzer

# A hot deployment may leave the earlier engine in the Streamlit worker.
if "v0.8.0" not in (key_analyzer.__doc__ or ""):
    from importlib import reload
    reload(key_analyzer)

analyze_audio_file = key_analyzer.analyze_audio_file
format_seconds = key_analyzer.format_seconds


APP_NAME = "KeyFinder"
APP_VERSION = "v0.9.1 Public Beta"

SUPPORTED_EXTENSIONS = ["mp3", "wav", "m4a", "flac"]
MAX_UPLOAD_MB = 300
MAX_TRACKS = 10
FEEDBACK_URL = "https://docs.google.com/forms/d/e/1FAIpQLSdJakasGC3xpN3h1u2V6T48DcWVus0x3l3NTFVPXzp9q-f8vg/viewform"


KEY_GUIDE = """
### Major / MinorとCamelotの対応

- **Major（長調）＝ Camelot B**
- **Minor（短調）＝ Camelot A**
- 例：`G Major（長調） = 9B`
- 例：`E Minor（短調） = 9A`

同じ番号のAとBは相対調の関係です。構成音が近いため、
自動解析ではMajorとMinorの判別が曖昧になる場合があります。

| 番号 | Minor（短調）/ A | Major（長調）/ B |
|---:|---|---|
| 1 | G♯ Minor / 1A | B Major / 1B |
| 2 | D♯ Minor / 2A | F♯ Major / 2B |
| 3 | A♯ Minor（B♭ Minor）/ 3A | C♯ Major（D♭ Major）/ 3B |
| 4 | F Minor / 4A | G♯ Major（A♭ Major）/ 4B |
| 5 | C Minor / 5A | D♯ Major（E♭ Major）/ 5B |
| 6 | G Minor / 6A | A♯ Major（B♭ Major）/ 6B |
| 7 | D Minor / 7A | F Major / 7B |
| 8 | A Minor / 8A | C Major / 8B |
| 9 | E Minor / 9A | G Major / 9B |
| 10 | B Minor / 10A | D Major / 10B |
| 11 | F♯ Minor / 11A | A Major / 11B |
| 12 | C♯ Minor / 12A | E Major / 12B |
"""


CUSTOM_CSS = """
<style>
:root{--lime:#b6fa45;--stroke:#30353b;--muted:#acb3bd;--panel:#15191e}
.stApp{background:#0c0e11!important;color:#f5f7f9!important;color-scheme:dark}
.stApp header[data-testid=stHeader]{background:transparent}
.stApp .block-container{max-width:1000px;padding:3.6rem 2rem 2rem}
.stApp :is([data-testid=stMarkdownContainer], [data-testid=stWidgetLabel], [data-testid=stCaptionContainer]){color:inherit}
.stApp [data-testid=stCaptionContainer] p{color:var(--muted);font-size:13px}
.kf-mono,.kf-strip,.kf-tag,.kf-foot,.kf-axis{font:600 11px/1.4 ui-monospace,Menlo,monospace;letter-spacing:.12em}
.kf-strip,.kf-foot,.kf-axis{display:flex;align-items:center;justify-content:space-between;color:var(--muted)}
.kf-strip{padding:0 1px 14px;border-bottom:1px solid var(--stroke)}
.kf-strip b{color:var(--lime);font-size:12px;letter-spacing:.05em}
.kf-logo{height:24px;display:flex;gap:3px;align-items:center;margin-right:11px}
.kf-logo i{background:var(--lime);width:4px;border-radius:2px}
.kf-strip span{display:flex;align-items:center}
.kf-banner{position:relative;overflow:hidden;padding:43px 0 42px;isolation:isolate}
.kf-title{font:900 italic clamp(58px,8vw,86px)/1 'Helvetica Neue',Arial,sans-serif;letter-spacing:-.075em;margin:0 0 14px;padding:0 0 5px}
.kf-title span{color:var(--lime)}
.kf-sub{font-size:clamp(14px,1.6vw,17px);color:#d2d7de;line-height:1.7;font-weight:500}
.kf-art{position:absolute;inset:0 0 0 auto;width:54%;z-index:-1;overflow:hidden;background:radial-gradient(ellipse at 65% 50%,#769a3929, transparent 68%);mask-image:linear-gradient(to right,transparent,#000 19%,#000 94%,transparent)}
.kf-art:before{content:"";position:absolute;inset:0;background:linear-gradient(90deg,#bec6bf13 1px,transparent 1px),linear-gradient(#bec6bf13 1px,transparent 1px);background-size:23px 23px;mask-image:linear-gradient(transparent,black 30%,black 70%,transparent)}
.kf-record{position:absolute;left:53%;top:52%;width:346px;height:346px;transform:translate(-50%,-50%);border-radius:50%;border:2px solid #51565a;background:repeating-radial-gradient(circle,#0000 0 1.4px,#090c10ba 1.65px 2.25px),conic-gradient(from -25deg,#08090b,#161a20 9%,#575c61 15%,#272a2e 20%,#0a0c0f 32%,#171a1e 40%,#08090b 50%,#191b1e 58%,#575c61 65%,#121518 75%,#08090b);box-shadow:0 0 0 4px #171b1e,0 0 0 5px #62696e,0 0 0 10px #101214,0 0 0 12px #35383a,0 8px 36px #0009,inset 0 0 0 6px #101115}
.kf-record:before{content:"";position:absolute;inset:17%;border:2px solid #0a0a0acc;border-radius:50%;box-shadow:0 0 0 1px #ffffff14,0 0 0 29px #0001,0 0 0 31px #0009,0 0 0 32px #ffffff14}
.kf-label{position:absolute;inset:33%;border-radius:50%;background:radial-gradient(circle,#ddd 0 2px,#45494d 3px,#08090b 4px 6px,transparent 6.5px),repeating-radial-gradient(circle,transparent 0 45px,#19292450 46px,transparent 47px),linear-gradient(140deg,#d6ff76,#9bee26);color:#0c1208;box-shadow:0 0 0 8px #131516,0 0 0 10px #0008;text-align:center;transform:rotate(-22deg);font:900 italic 17px Arial,sans-serif;letter-spacing:-1px;padding-top:22px}
.kf-label small{display:block;margin-top:37px;font:700 8px monospace;letter-spacing:.14em}
.kf-arm{position:absolute;width:13px;height:175px;left:83%;top:-17px;transform:rotate(18deg);background:linear-gradient(90deg,#3f4146,#c3c7cc 18%,#fafcff 30%,#8d9297 52%,#33363a 83%,#91969e);box-shadow:5px 8px 8px #000a;border-radius:5px}
.kf-arm:after{content:"";position:absolute;top:145px;left:-9px;width:31px;height:58px;border:1px solid #676d6f;border-radius:6px 6px 3px 3px;background:radial-gradient(circle at 50% 22%,#0b0c10 2px,#80878b 3px,transparent 4px),linear-gradient(#0000 82%,var(--lime) 82%),linear-gradient(90deg,#23262b,#444b50,#171a1e);box-shadow:4px 5px 7px #0007}
.st-key-deck,.st-key-result{background:linear-gradient(125deg,#1b2026,#15181d 66%);border:1px solid #373d44;border-radius:18px;padding:24px 26px;box-shadow:inset 0 1px #ffffff08,0 12px 36px #0003}
.kf-heading{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:19px;font-weight:700;letter-spacing:.02em}
.kf-tag{color:#b0bac4;font-size:11px;letter-spacing:.04em}
.kf-led{display:inline-block;width:8px;height:8px;background:var(--lime);box-shadow:0 0 11px #b6fa4580;border-radius:50%;margin:0 10px 2px 0}
.stApp [data-testid=stFileUploaderDropzone]{background:#0e1115;border:1.5px dashed #59616b;border-radius:11px;padding:18px 22px;min-height:86px;transition:border-color .15s}
.stApp [data-testid=stFileUploaderDropzone]:hover{border-color:var(--lime)}
.stApp [data-testid=stFileUploaderDropzoneInstructions] svg{color:var(--lime);fill:var(--lime)}
.stApp [data-testid=stFileUploaderDropzoneInstructions] :is(span,small){color:#c2cbd3}
.stApp [data-testid=stFileUploaderDropzone] button{color:#f6f8fa;background:#292f36;border:1px solid #48515a;font-weight:600;padding:.5rem 1rem;border-radius:8px}
.stApp [data-testid=stFileUploaderDropzone] button:hover{border-color:var(--lime);color:var(--lime)}
.stApp [data-testid=stBaseButton-primary]{background:var(--lime);border:0;color:#101508;border-radius:9px;min-height:52px;box-shadow:inset 0 1px 0 #e4ffa7}
.stApp [data-testid=stBaseButton-primary]:hover{background:#cbff70;box-shadow:0 0 20px #b6fa4522}
.stApp [data-testid=stBaseButton-primary] p{font-size:16px;font-weight:750;letter-spacing:.04em;color:#0a1107}
.stApp [data-testid=stBaseButton-primary]:disabled{opacity:.55}
/* Streamlit 1.69 wraps each option. Size the wrappers and retain native inputs for keyboard use. */
.st-key-deck [role=radiogroup]{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);gap:4px;background:#0d1014;border-radius:9px;padding:4px;border:1px solid var(--stroke);width:100%}
.st-key-deck [role=radiogroup]>*{min-width:0;width:100%;margin:0}
.st-key-deck label[data-testid=stRadioOption]{display:grid;place-items:center;width:100%;margin:0;padding:0;border-radius:6px;min-height:42px;cursor:pointer;color:#c2c9d2}
.st-key-deck [data-testid=stRadioOption]>div{margin:0;padding:0;gap:0}
.st-key-deck [data-testid=stRadioOption]>div>div:not([data-testid=stMarkdownContainer]){display:none}
.st-key-deck [data-testid=stRadioOption] p{margin:0;text-align:center;font-weight:600;white-space:nowrap;color:inherit}
.st-key-deck [data-testid=stRadioOption]:hover{background:#ffffff12}
.st-key-deck label[data-testid=stRadioOption]:has(input:checked){background:#283320;color:var(--lime);box-shadow:inset 0 0 0 1px #b6fa454d}
.st-key-deck label[data-testid=stRadioOption]:has(input:focus-visible){outline:2px solid white;outline-offset:1px}
.st-key-deck [data-testid=stRadio] [data-testid=stWidgetLabel] p{color:#ccd3db;font-weight:600}
.stApp [data-testid=stExpander] details{border:1px solid var(--stroke);border-radius:10px;background:#121519;color:#d5dbe3}
.stApp [data-testid=stExpander] summary:hover{color:var(--lime)}
.stApp [data-testid=stExpander] summary p{font-weight:550}
.stApp [data-testid=stExpander] table{color:#d5dbe3}
.stApp [data-testid=stExpander] :is(th,td){border-color:#373c45}
.stApp [data-testid=stExpander] th{background:#252930}
.stApp [data-testid=stFileUploaderFile] *{color:#d6dbe1}
.stApp [data-testid=stFileUploaderDropzone] button p{font-size:0}
.stApp [data-testid=stFileUploaderDropzone] button p:after{content:"ファイルを選ぶ";font-size:14px}
.stApp [data-testid=stFileUploaderDropzoneInstructions] span{font-size:0}
.stApp [data-testid=stFileUploaderDropzoneInstructions] span:after{content:"ここにドラッグ＆ドロップ　｜　MP3 / WAV / M4A / FLAC";font-size:14px}
.stApp [data-testid=stFileUploaderDropzone]{align-items:center}
.stApp [data-testid=stFileUploaderDropzoneInstructions]{padding:0}
.stApp [data-testid=stCaptionContainer] p,.stApp [data-testid=stCaptionContainer]{opacity:1;color:#b4bdc8}
.stApp [data-testid=stTabs] [role=tab]:is(:hover,[aria-selected=true]) p{color:var(--lime)}
.stApp [data-baseweb=tab-highlight]{background-color:var(--lime)}
.stApp [data-testid=stProgress] [role=progressbar]>div>div{background-color:var(--lime)}
.kf-foot{padding:12px 0 16px;color:#959faa;font-size:11px}
.kf-values{display:grid;grid-template-columns:1.6fr 1fr 1fr 1fr;gap:12px}
.kf-values>div{background:#0b0e12;padding:15px;border-radius:8px}
.kf-values b{display:block;color:var(--lime);font:700 clamp(22px,3.3vw,32px)/1.3 ui-monospace,Menlo,monospace;letter-spacing:-.055em}
.kf-values small{color:#b3bbc5}
.kf-wave{height:84px;display:flex;gap:1px;align-items:center;background:repeating-linear-gradient(90deg,#fff1 0 1px,transparent 1px 12.5%),#0c0f12;position:relative}
.kf-wave i{background:linear-gradient(#b6fa45,#4dce97);flex:1}
.kf-values{grid-template-columns:1.45fr 1fr 1.5fr .85fr}
.kf-values .kf-alt{font-size:.65em;color:#d1dfeb;white-space:nowrap}
.kf-map{--cue:#ffb368;color:#ecf1f6;font-variant-numeric:tabular-nums}
.kf-map button{appearance:none;color:inherit;font:inherit;cursor:pointer;border:0}
.kf-map button:focus-visible{outline:2px solid white;outline-offset:2px}
.kf-map .kf-wave{margin-top:10px;gap:0;border-radius:7px}
.kf-bars{display:flex;align-items:center;position:absolute;height:100%;gap:1px}
.kf-map .kf-pin{position:absolute;top:0;bottom:0;transform:translateX(-50%);width:20px;background:linear-gradient(90deg,transparent 44%,var(--cue) 44% 56%,transparent 56%);padding:0}
.kf-pin span,.kf-num{background:var(--cue);color:#121315;border-radius:5px;display:grid;place-items:center;width:21px;height:21px;font:bold 13px monospace}
.kf-pin span{position:absolute;top:0;left:0}
.kf-pin:nth-of-type(even) span{top:auto;bottom:0}
.kf-map .kf-playhead{position:absolute;top:0;bottom:0;width:2px;background:white;box-shadow:0 0 6px black;pointer-events:none}
.kf-map .kf-row{display:grid;grid-template-columns:24px 78px 1fr auto 26px;align-items:center;width:100%;gap:12px;background:#101419;border:1px solid #343b42;border-radius:9px;text-align:left;margin-top:7px;padding:11px 14px;line-height:1.3}
.kf-map .kf-row:hover,.kf-map .kf-row.active{background:#28221c;border-color:var(--cue)}
.kf-map .kf-row.active .kf-play,.kf-map .kf-pin.active span{background:var(--lime);color:#101419}
.kf-time{font:bold 16px ui-monospace,monospace;color:var(--cue)}
.kf-shift{font-weight:700;font-size:14px;color:#ccdae6}
.kf-map .kf-play{display:grid;place-items:center;border-radius:50%;background:#2c333b;width:26px;height:26px;font-size:12px}
.kf-note{color:#bbc3cb;font-size:13px;margin:10px 0 2px}
@media(max-width:700px){
.kf-bars{gap:0}
.kf-map .kf-row{grid-template-columns:21px 66px 1fr 24px;gap:4px 9px;padding:10px}
.kf-time{font-size:14px}
.kf-change{grid-area:2/2/3/5;font-size:14px}
.kf-shift{font-size:12px;text-align:right}
.kf-values .kf-alt{display:inline-block;font-size:15px}
}

.kf-axis{margin-top:6px}
@media(max-width:700px){
.stApp .block-container{padding:3.6rem 15px 20px}
.kf-strip{font-size:10px;padding-bottom:10px}
.kf-banner{padding:32px 0 23px}
.kf-title{font-size:clamp(40px,11.7vw,65px);margin-bottom:8px}
.kf-sub{font-size:13px;max-width:61%;line-height:1.65}
.kf-art{width:44%;mask-image:linear-gradient(to right,transparent,#000 24%,#000 92%,transparent)}
.kf-record{transform:translate(-50%,-50%) scale(.54);left:70%}
.kf-arm{display:none}
.st-key-deck,.st-key-result{padding:16px 14px;border-radius:13px}
.kf-heading{font-size:17px}
.kf-tag{font-size:10px}
.stApp [data-testid=stFileUploaderDropzone]{flex-flow:column;gap:12px;padding:14px}
.stApp [data-testid=stFileUploaderDropzone] button{width:100%;min-height:43px}
.kf-values{grid-template-columns:1fr 1fr;gap:8px}
.kf-values>div{padding:10px}
.stApp [data-testid=stFileUploaderDropzoneInstructions] span:after{content:"MP3 / WAV / M4A / FLAC";font-size:12px}
.kf-sub{font-size:clamp(11px,3.35vw,14px)}
.kf-wave{gap:0}
.kf-tag{letter-spacing:0}
.kf-values b{font-size:clamp(17px,5.4vw,24px)}
.kf-heading{flex-wrap:wrap}
.kf-foot{font-size:10px;letter-spacing:.02em}
}
</style>
"""


class StreamlitProgress:
    """key_analyzerのコールバック形式をStreamlitへ変換する。"""

    def __init__(self) -> None:
        self._bar = st.progress(0, text="解析の準備中…")
        self._last_value = 0.0

    def __call__(
        self,
        value: float,
        desc: str | None = None,
        **_: Any,
    ) -> None:
        safe_value = max(self._last_value, min(1.0, float(value)))
        self._last_value = safe_value
        self._bar.progress(
            int(round(safe_value * 100)),
            text=desc or "解析中…",
        )

    def finish(self) -> None:
        self._bar.progress(100, text="解析完了！")
        time.sleep(0.25)
        self._bar.empty()

    def fail(self) -> None:
        self._bar.empty()


def write_temporary_audio(
    file_bytes: bytes,
    original_name: str,
) -> str:
    suffix = Path(original_name).suffix.lower()

    if suffix not in {".mp3", ".wav", ".m4a", ".flac"}:
        raise ValueError("対応していないファイル形式です。")

    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=suffix,
        prefix="aryth_key_finder_",
        delete=False,
    ) as temporary_file:
        temporary_file.write(file_bytes)
        temporary_file.flush()
        return temporary_file.name


def analyze_uploaded_audio(
    file_bytes: bytes,
    filename: str,
    sensitivity: str,
    notation: str,
) -> tuple[Any, ...]:
    temporary_path: str | None = None
    progress = StreamlitProgress()

    try:
        temporary_path = write_temporary_audio(
            file_bytes=file_bytes,
            original_name=filename,
        )

        result = analyze_audio_file(
            audio_path=temporary_path,
            sensitivity=sensitivity,
            notation=notation,
            progress_callback=progress,
        )
        progress.finish()
        return result

    except Exception:
        progress.fail()
        raise

    finally:
        if temporary_path:
            try:
                os.remove(temporary_path)
            except OSError:
                pass

        gc.collect()


def describe_failure(error: Exception) -> str:
    """
    失敗の理由を日本語で説明する。

    MemoryErrorのように、そのまま文字列化すると空になる例外がある。
    以前は「原因：」の後ろが空欄になり、何も分からなかった。
    """
    if isinstance(error, MemoryError):
        return (
            "**メモリが足りませんでした。**\n\n"
            "曲が長いか、サーバーが混み合っています。次を試してください。\n\n"
            "- しばらく待ってからもう一度実行する\n"
            "- 短い曲、または曲の一部を切り出して試す\n"
            "- ブラウザを再読み込みしてから実行する"
        )

    if isinstance(error, ValueError):
        if "秒以上" in str(error) or "短すぎ" in str(error) or "20分以内" in str(error):
            return "前後の無音を除いて12秒以上、全体で20分以内の音源を選んでください。"
        return "音源を読み取れませんでした。音程のある区間が含まれるか確認し、WAVやMP3に変換してお試しください。"
    return "解析に失敗しました。時間をおいて再試行するか、別のファイルを選んでください。"


# Only static code runs here. The audio stays in the existing Streamlit player.
CUE_SCRIPT = """
<script>
(() => {
  const map = document.querySelector('.kf-map');
  if (!map) return;
  const message = map.querySelector('.kf-note');
  const help = message.textContent;
  const head = map.querySelector('.kf-playhead');
  const buttons = [...map.querySelectorAll('button[data-cue]')];
  const player = document.querySelector('.st-key-preview audio');
  if (!player) {
    message.textContent = '試聴できない場合は、上のプレーヤーで時刻を指定してください。';
    return;
  }
  if (player.kfCleanup) player.kfCleanup();
  const events = new AbortController();
  const options = {signal: events.signal};
  let selected = null, stop = 0;
  function select(id) {
    selected = id;
    buttons.forEach(button => {
      const active = button.dataset.cue === id;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
      const icon = button.querySelector('.kf-play');
      if (icon) icon.textContent = active ? 'Ⅱ' : '▶';
    });
    if (!id) message.textContent = help;
  }
  function update() {
    if (!map.isConnected) {events.abort(); return;}
    head.style.left = Math.min(100, player.currentTime / Number(map.dataset.duration) * 100) + '%';
    if (selected && player.currentTime >= stop) player.pause();
  }
  player.kfCleanup = () => events.abort();
  player.addEventListener('timeupdate', update, options);
  player.addEventListener('pause', () => select(null), options);
  buttons.forEach(button => button.addEventListener('click', async () => {
    const id = button.dataset.cue;
    if (selected === id && !player.paused) {player.pause(); return;}
    const time = Number(button.dataset.time);
    stop = time + 5;
    select(id);
    message.textContent = '試聴中　' + button.getAttribute('aria-label') + '　／　もう一度押すと停止';
    try {
      player.currentTime = Math.max(0, time - 5);
      await player.play();
    } catch {
      if (selected !== id) return;
      select(null);
      message.textContent = '上のプレーヤーで再生してください。再生できない場合は、WAVまたはMP3でお試しください。';
    }
  }, options));
  update();
})();
</script>
"""


def render_cues(changes, details):
    times = details["転調秒"]
    duration = details.get("音源秒数", details["解析秒数"])
    offset = details.get("先頭無音秒", 0)
    levels = details["音量グラフ"]
    bars = ''.join(f'<i style="height:{int(v)}%"></i>' for v in levels)
    pins, rows = [], []
    for n, (time_sec, row) in enumerate(zip(times, changes.to_dict("records")), 1):
        stamp = format_seconds(time_sec)
        before, after = (escape(row[k].split("（")[0]) for k in ("転調前", "転調後"))
        shift = escape(row["推定移調量"])
        if row["種類"] == "元キーへ復帰":
            shift += " · 復帰"
        label = f'{n}番　{stamp}　{before} → {after}　{shift}'
        attrs = (f'type="button" data-cue="{n}" data-time="{float(time_sec)}" '
                 f'aria-label="{label}" aria-pressed="false"')
        pins.append(f'<button class="kf-pin" {attrs} style="left:{100*time_sec/duration:.3f}%">'
                    f'<span>{n}</span></button>')
        rows.append(f'<button class="kf-row" {attrs}><span class="kf-num">{n}</span>'
                    f'<span class="kf-time">{stamp}</span><span class="kf-change">{before} → {after}</span>'
                    f'<span class="kf-shift">{shift}</span><span class="kf-play">▶</span></button>')
    note = "番号か行を押すと、転調の前後5秒を試聴できます。" if times else "明確な転調は検出されませんでした。"
    st.html(
        f'<div class="kf-map" data-duration="{float(duration)}">'
        '<div class="kf-heading">転調マップ<span class="kf-tag">音源先頭からの時刻</span></div>'
        f'<div class="kf-wave"><div class="kf-bars" aria-hidden="true" '
        f'style="left:{100*offset/duration:.3f}%;width:{100*details["解析秒数"]/duration:.3f}%">{bars}</div>'
        f'{"".join(pins)}<span class="kf-playhead"></span></div>'
        f'<div class="kf-axis"><span>0:00</span><span>{format_seconds(duration)}</span></div>'
        f'<div class="kf-note" role="status">{note}</div>{"".join(rows)}</div>'
        + (CUE_SCRIPT if times else ""),
        unsafe_allow_javascript=True,
    )


def render_results(result, filename, elapsed) -> None:
    markdown, segments, changes, candidates, details = result
    key = details["推定主調"].split("（")[0]
    bpm = float(details["推定BPM"] or 0)
    alt = float(details.get("BPMの倍半候補") or 0)
    tempo = f"{bpm:g}" if bpm else "—"
    if bpm and alt and bpm != alt:
        tempo += f' <span class="kf-alt">/ {alt:g}</span>'
    code = details.get("Camelot")
    if not code:
        match = segments.loc[segments["推定キー"] == details["推定主調"], "Camelot"]
        code = match.iloc[0] if len(match) else "—"
    stats = [
        ("KEY", key),
        ("CAMELOT", code),
        ("BPM · 倍／半分" if alt else "BPM", tempo),
        ("転調", str(details["検出転調数"]) + " 回"),
    ]
    with st.container(key="result"):
        st.html('<div class="kf-heading"><span><i class="kf-led"></i>解析結果</span>'
                f'<span class="kf-tag">{elapsed:.1f} SEC</span></div>')
        st.text(filename)
        st.html('<div class="kf-values">' + ''.join(
            f'<div><small>{label}</small><b>{value}</b></div>'
            for label, value in stats) + '</div>')
        if details.get("音量グラフ"):
            render_cues(changes, details)
        st.caption(f'キーの参考信頼度 {details["参考信頼度"]:.0f}%　·　正解率ではありません。')
        panels = st.tabs(["区間", "転調", "候補", "詳細"])
        for panel, frame in zip(panels, [segments, changes, candidates]):
            with panel:
                if frame.empty:
                    st.write("該当する区間はありません。")
                else:
                    st.dataframe(frame, width="stretch", hide_index=True)
        with panels[3]:
            st.markdown(markdown, unsafe_allow_html=True)
            with st.expander("解析データ"):
                st.json({k:v for k,v in details.items() if k not in {"ファイル名", "音量グラフ"}})


def clear_result():
    st.session_state.batch = {}
    st.session_state.pop("track_choice", None)


def preview(track):
    mime = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac", ".wav": "audio/wav"}
    with st.container(key="preview"):
        st.audio(track.getvalue(), format=mime.get(Path(track.name).suffix.lower(), "audio/wav"))


def analyze_batch(tracks, sensitivity, notation):
    status = st.empty()
    for i, track in enumerate(tracks):
        if i in st.session_state.batch and st.session_state.batch[i][0] is not None:
            continue
        if len(tracks) > 1:
            status.text(f"解析中　{i+1} / {len(tracks)}　{track.name}")
        start = time.perf_counter()
        try:
            result = analyze_uploaded_audio(track.getvalue(), track.name, sensitivity, notation)
        except Exception as error:
            entry = (None, 0, describe_failure(error))
        else:
            entry = (result, time.perf_counter() - start, None)
        st.session_state.batch[i] = entry
    status.empty()


def show_batch(tracks):
    batch = st.session_state.batch
    ready = [i for i in range(len(tracks)) if i in batch and batch[i][0] is not None]
    if len(tracks) > 1:
        rows = []
        for i, track in enumerate(tracks):
            result, _, error = batch.get(i, (None, 0, None))
            details = result[-1] if result is not None else {}
            bpm = details.get("推定BPM")
            alt = details.get("BPMの倍半候補")
            rows.append({"#": i + 1, "ファイル名": track.name,
                         "キー": details["推定主調"].split("（")[0] if details else ("失敗" if error else "未解析"),
                         "Camelot": details.get("Camelot") or "—",
                         "BPM": f"{bpm:g}" if bpm else "—",
                         "倍／半分": f"{alt:g}" if alt and alt != bpm else "—",
                         "転調": str(details["検出転調数"]) + " 回" if details else "—"})
        st.html('<div class="kf-heading"><span><i class="kf-led"></i>解析一覧</span>'
                f'<span class="kf-tag">{len(ready)} / {len(tracks)} 曲成功</span></div>')
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"ファイル名": st.column_config.TextColumn(width="medium")})
    for i, (_, _, error) in batch.items():
        if error:
            st.text(f"{i+1:02}　{tracks[i].name}")
            st.error(error)
    if not ready:
        return
    index = ready[0]
    if len(tracks) > 1:
        index = st.selectbox("試聴・詳細を表示する曲", ready, key="track_choice",
                             format_func=lambda i: f"{i+1:02}　{tracks[i].name}")
        preview(tracks[index])
    result, elapsed, _ = batch[index]
    render_results(result, tracks[index].name, elapsed)


st.set_page_config(page_title="KeyFinder | キー・BPM・転調解析", page_icon="🎛️", layout="wide")
if "batch" not in st.session_state:
    clear_result()
st.html(CUSTOM_CSS)

HEADER = """
<div class="kf-strip">
  <span><span class="kf-logo" aria-hidden="true"><i style="height:8px"></i><i style="height:17px"></i><i style="height:24px"></i><i style="height:13px"></i><i style="height:19px"></i></span>DJ AUDIO ANALYZER</span>
  <b>完全無料</b>
</div>
<div class="kf-banner">
  <div class="kf-art" aria-hidden="true"><div class="kf-record"><div class="kf-label">KeyFinder<small>33 ⅓ RPM</small></div></div><div class="kf-arm"></div></div>
  <div class="kf-title" role="heading" aria-level="1">Key<span>Finder</span></div>
  <div class="kf-sub">キー・BPM・転調を一括解析。<br>Camelot表記にも対応。</div>
</div>
"""
st.html(HEADER)
sensitivities = {"低め": "低め（誤検出を抑える）", "標準": "標準", "高め": "高め（短い転調も拾う）"}
with st.container(key="deck"):
    st.html('<div class="kf-heading"><span><i class="kf-led"></i>音源を選択</span>'
            '<span class="kf-tag">1曲 12秒〜20分</span></div>')
    st.caption("音源を選ぶとサーバーに送信されます。KeyFinderは音源をこの画面での解析と試聴にのみ使用し、長期保存しません。")
    st.caption("音源を選ぶ前に、ページ下部の「利用規約」と「プライバシーポリシー」をご確認ください。")
    st.caption("複数選択可　·　最大10曲、合計300 MBまで")
    tracks = st.file_uploader(
        "音源ファイルを選ぶ", type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True, max_upload_size=MAX_UPLOAD_MB, label_visibility="collapsed", on_change=clear_result,
    )
    total = sum(t.size for t in tracks)
    over_limit = len(tracks) > MAX_TRACKS or total > MAX_UPLOAD_MB * 1024**2
    if over_limit:
        st.error("最大10曲、合計300 MBまでです。ファイル名の横の × で曲を減らしてください。")
    elif len(tracks) == 1:
        preview(tracks[0])
    elif tracks:
        st.caption(f"{len(tracks)}曲選択中　·　合計 {total / 1024**2:.1f} MB　·　1曲ずつ順番に解析します。")
    a, b = st.columns([1.22, 1], gap="small")
    with a:
        choice = st.radio("転調検出の感度", list(sensitivities), index=1, horizontal=True, width="stretch",
                          help="誤検出を減らすときは低め、短い転調を探すときは高めに設定してください。", on_change=clear_result)
        sensitivity = sensitivities[choice]
    with b:
        notation = st.radio("キーの表記", ["♯優先", "♭優先"], horizontal=True, width="stretch",
                            help="同じ高さの音を F♯ または G♭ のように表記します。", on_change=clear_result)
    selection = (tuple((t.file_id, t.name, t.size) for t in tracks), sensitivity, notation, APP_VERSION)
    if st.session_state.get("selection") != selection:
        clear_result()
        st.session_state.selection = selection
    done = sum(entry[0] is not None for entry in st.session_state.batch.values())
    label = f"{len(tracks)}曲を一括解析" if len(tracks) > 1 else "解析する"
    if st.session_state.batch and done < len(tracks):
        label = f"残りの{len(tracks) - done}曲を再解析"
    submitted = st.button(label, icon=":material/graphic_eq:", type="primary", width="stretch",
                          disabled=not tracks or over_limit)
    if submitted and tracks and not over_limit:
        if done == len(tracks):
            st.toast("同じ音源と設定の解析結果を表示しています。")
        else:
            analyze_batch(tracks, sensitivity, notation)

if st.session_state.batch and not over_limit:
    show_batch(tracks)

with st.expander("音源の取り扱いと使い方"):
    st.markdown("""
**複数曲をまとめて解析するには？**

最大10曲、合計300 MBまで選べます。一覧の番号と同じ番号の曲を選ぶと、試聴と転調マップの表示が切り替わります。
解析中はページを開いたままにしてください。音源の追加・削除や設定の変更で結果がリセットされます。

**音源はいつ送信されますか？**

ファイルを選んだ時点で、Streamlit Community Cloud のサーバーに送信されます。
利用する権利のある音源を選び、機密性の高い音源のアップロードはお控えください。

**解析後も音源は残りますか？**

解析用の一時ファイルは、処理の終了時に自動で削除を試みます。
試聴や再解析のため、選択中の音源はサーバーのメモリに一時的に残ります。
使い終わったら、ファイル名の横の **×** を押すと、音源の選択が解除され、解析結果も画面から消えます。

転調マップの番号や行を押すと、転調の5秒前から5秒後まで試聴できます。BPMは推定値の右に倍または半分の候補を表示します。

転調検出は「標準」から試してください。短い転調を探すなら「高め」、誤検出が多いときは「低め」がおすすめです。
""")
with st.expander("Camelot対応表　／　全24キー"):
    st.markdown(KEY_GUIDE)
with st.expander("判定精度について"):
    st.markdown("""
- キーとBPMは自動推定です。音程のない打楽器が中心の区間では精度が下がります。
- C Major と A Minor のような平行調は構成音が同じで、取り違えることがあります。平行調間の移動は転調に数えません。
- 転調位置は元の音源の先頭からの推定時刻です。短い転調や音階の変化が小さい転調を見逃す場合があります。
- BPMは実際の倍や半分になる場合があります。詳細の候補も参考にしてください。
""")
with st.expander("利用規約"):
    st.markdown(f"""
**KeyFinder のご利用にあたって**　｜　2026年12月30日制定

KeyFinderは、音源のキー・BPM・転調を推定する無料のベータ版サービスです。
ご利用にはこの規約が適用されます。内容に同意のうえ、音源を選択してください。

**1. 利用できる音源**

ご自身で制作した音源など、サーバーへの送信・解析・試聴に必要な権利や許諾がある音源だけを選んでください。
音源の権利は元の権利者に帰属します。KeyFinderは、解析と試聴に必要な範囲で音源を一時的に複製・処理します。

**2. 禁止事項**

第三者の著作権・プライバシーなどを侵害する行為、不正アクセス、利用制限の回避、過度な連続送信などサービスの運営を妨げる行為は禁止します。

**3. 解析結果とサービスの提供**

判定結果は推定値です。正確性や継続的な利用を保証するものではありません。重要な場面では、ご自身でも音源をご確認ください。
保守、障害、混雑、不正利用への対応などにより、機能の変更や利用の制限・停止を行う場合があります。
この規約は、法令上認められる利用者の権利を制限するものではありません。

**4. 変更・お問い合わせ**

規約を変更する際は、変更内容と適用開始日をこのページでお知らせします。
ご意見や不具合は[お問い合わせフォーム]({FEEDBACK_URL})で受け付けています。
""")

with st.expander("プライバシーポリシー"):
    st.markdown(f"""
**KeyFinder で扱う情報**　｜　2026年12月30日制定

KeyFinderは、音源の解析とお問い合わせで、次のように情報を取り扱います。

**1. 音源・ファイル名・解析結果**

ファイルを選択した時点で、音源とファイル名が Streamlit Community Cloud のサーバーに送信されます。
KeyFinderは解析結果の表示と試聴のためにこれらの情報を使用します。音源を公開したり、AI の学習に使用したりすることはありません。
ファイル名に個人情報を含めず、機密性の高い音源は送信しないでください。

解析用の一時ファイルは、処理終了時に削除を試みます。試聴や再解析のため、選択中の音源や結果はサーバーのメモリに一時的に残ります。
ファイル名の横の **×** で選択を解除し、画面から結果を消せます。サーバー上の全データの即時消去を保証する操作ではありません。

**2. お問い合わせと AI による集計**

Google フォームでは、回答日時、種類、詳しい内容、任意で入力した曲名・判定結果・端末情報などを受け取ります。
氏名やメールアドレスの入力は不要です。個人情報、音源の URL、未公開情報は記入しないでください。

回答は Google フォームと非公開の Google スプレッドシートに保存し、Google Apps Script でKeyFinder の運営に使用する Gmail アカウント に転送します。
不具合の把握や機能改善のため、回答内容を OpenAI の Codex で分類・要約します。解析用に選択した音源は、この集計には送信しません。
回答や集計結果は音源とは別に保存し、自動削除の期限は設けていません。

**3. 外部サービスとアクセス情報**

サイトの配信・利用状況の集計・障害対応のため、配信事業者がアクセス日時、IP アドレス、Cookie などを扱う場合があります。
各サービスの取り扱いは [Streamlit](https://streamlit.io/privacy-policy)・[Google](https://policies.google.com/privacy?hl=ja)・[OpenAI](https://openai.com/ja-JP/policies/privacy-policy/) の各ポリシーをご参照ください。

**4. お問い合わせ・変更**

情報の取り扱いに関するご相談や削除のご希望は、[お問い合わせフォーム]({FEEDBACK_URL})の「その他」からお知らせください。
対象の回答日時や種類など、個人情報を含まない手がかりを添えてください。匿名のため、対象を特定できない場合があり、個別の返信はできません。
この方針を変更した場合は、このページに内容と更新日を掲載します。
""")

with st.container(key="feedback", border=True):
    st.html('<div class="kf-heading"><span><i class="kf-led"></i>お問い合わせ・不具合報告</span></div>')
    st.write("判定の誤りや使いにくい点、追加してほしい機能をお知らせください。"
             "転調のご報告には、曲名と該当する時刻があると助かります。")
    st.caption("匿名で送信できます。回答は改善のためにAIで分類・要約します。個人情報や音源のURLは記入しないでください。個別の返信はできません。")
    st.link_button("Googleフォームを開く", FEEDBACK_URL, icon=":material/open_in_new:", width="stretch")

st.html(f'<div class="kf-foot"><span>KeyFinder　/　{APP_VERSION}</span><span>BY ARYTH</span></div>')
