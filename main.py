import av
_orig_av_open = av.open
def _patched_av_open(*args, **kwargs):
    kwargs.pop("metadata_errors", None)
    return _orig_av_open(*args, **kwargs)
av.open = _patched_av_open
 
import yt_dlp
from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
 
 
# 1. Load Meta's NLLB-200 model
print("Loading translation model...")
trans_model_name = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(trans_model_name, src_lang="eng_Latn")
translator_model = AutoModelForSeq2SeqLM.from_pretrained(trans_model_name)
 
def translate_to_arabic(text):
    inputs = tokenizer(text, return_tensors="pt")
    translated_tokens = translator_model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("arb_Arab"),
        max_length=256
    )
    return tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
 
# 2. Paste your YouTube video URL here
youtube_url = "https://www.youtube.com/watch?v=t9j8lCUGZXo&list=PLTjRvDozrdlxj5wgH4qkvwSOdHLOCx10f&index=13"
print("Fetching audio stream from YouTube...")
 
ydl_opts = {
    'format': 'bestaudio/best',
    'quiet': True,
    'cachedir': './yt_cache',
    'noplaylist': True
}
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(youtube_url, download=False)
    audio_url = info.get('url') or next(
        f['url'] for f in reversed(info.get('formats', []))
        if f.get('acodec') != 'none' and f.get('url')
    )
 
# 3. Transcribe speech, print to terminal, AND save to .srt in one pass
print("Listening and translating...\n")
whisper = WhisperModel("base", device="cpu", compute_type="int8")
segments, _ = whisper.transcribe(audio_url)
 
def format_srt_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"
 
with open("arabic_subtitles.srt", "w", encoding="utf-8") as srt_file:
    for i, segment in enumerate(segments, start=1):
        en_text = segment.text.strip()
        ar_text = translate_to_arabic(en_text)
 
        # Save cleanly to arabic_subtitles.srt in your project folder
        srt_file.write(f"{i}\n")
        srt_file.write(f"{format_srt_time(segment.start)} --> {format_srt_time(segment.end)}\n")
        srt_file.write(f"{ar_text}\n\n")
        srt_file.flush()
       
        # Simple single-line progress indicator
        print(f"\rTranslated {i} lines...", end="", flush=True)
       
print("Done! Saved to arabic_subtitles.srt")
