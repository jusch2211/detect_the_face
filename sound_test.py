import pyttsx3

engine = pyttsx3.init()
# Alle verfügbaren Stimmen anzeigen
for voice in engine.getProperty('voices'):
    print(voice.id, voice.name, voice.languages)

# Deutsche Stimme auswählen (Beispiel: Stimme enthält 'german' oder 'de')
for voice in engine.getProperty('voices'):
    # voice.languages kann entweder bytes oder str enthalten
    lang = voice.languages[0]
    if isinstance(lang, bytes):
        lang = lang.decode().lower()
    else:
        lang = lang.lower()
    if 'de' in lang or 'german' in voice.name.lower():
        engine.setProperty('voice', voice.id)
        break

engine.say("Hallo, das ist eine deutsche Stimme.")
engine.runAndWait()