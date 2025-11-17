from chatterbox.mtl_tts import (
    ChatterboxMultilingualTTS,
    SUPPORTED_LANGUAGES
)

if __name__ == "__main__":
    try:
        MODUL = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    except Exception as e:
        print(f"Failed to load ChatterboxMultilingualTTS: {e}")
        raise

kr_text = "안녕하세요. 이것은 한국어 음성 합성 테스트입니다."
kr_wav = MODUL.generate(kr_text, language_id="ko")
print(len(kr_wav))