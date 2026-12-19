# GrappleMap Neon Lab – fortsättning från senaste Codex-tråden

**Behåll j10 som jämförelse. Varken v31, v32 eller den nya bröstkorgsöverföringen är klara för produktion.** Inga av källfilerna har skrivits över. Kod, omprov och diagnostiska exporter ligger i den här separata mappen. Codex-tråd: 01a28aba-30ff-7210-ac21-9fdf60f457f3.

## Börja här

1. **Referens med 42 ben:** öppna `../stage4-continuation-20261218/v6/exp_j10/j10.blend`. Ny kontroll: 18/18 grindar och 1 059 provpunkter vid 480 Hz utan kantöverträdelser; den gemensamma grenposen var oförändrad. De omexporterade GLB-filerna ligger i `j10-kontroll/glb/`. Visuella kontakt- och skulderfel finns ändå kvar.
2. **Codex senaste v32 med 53 ben, bara diagnostik:** `blue-neck-v32-reduced.blend` / `red-neck-v32-reduced.blend`; var och en har en separat syntetisk GLB med 3 648 trianglar. Partestet för sekvens 4626 ligger i `retarget-ik-v32-4626-clean-diagnostic.glb`, två riggaktioner. Den exporterade bildruta 19 verifierades i Chromium med Three.js r187: maxavvikelse mot Blender cirka 0,022 mm blå och 0,032 mm röd. Detta verifierar återgivningen, inte kontakten.
3. **Försök på själva överföringen:** `RESULTAT-bröstkorg-profiler.json`. Övre kroppens största ledpositionsavvikelse sjönk från 225 till 167 mm i den fulla profilen, men flest korsande triangelpar i en källbild ökade från 722 till 823. Fyra mildare profiler minskade också ledavvikelsen, men samtliga ökade det värsta kontaktutfallet i åtminstone en sekvens. Ingen variant valdes.

## Resultat och beslut

- Originalsekvenserna innehåller 69 nativa källbilder (19 + 37 + 13) vid 30 Hz. Jämförelsen v30/v32 räknade ytskärningar vid 1 059 punkter på den 480 Hz-samplade diagnostiska rörelsen, inklusive källbilderna. Max antal korsande triangelpar v30: 786; v32: 799. Antalet påverkas av trianguleringen; det är inte ett mått på kraft eller genomträngningsdjup.
- 2 821 punkter på den separata syntetiska höftböjningen: 0 kantöverträdelser blå, 102 röd i v30, v31 **och** v32. Minsta röda kantkvot 0,13757 mot gräns 0,18. Färre trianglar ändrade inte det.
- För den ursprungliga v32-överföringen nådde hand- och fotlederna sina mål inom 0,002 mm, medan övriga ledhuvuden låg upp till 225,1 mm fel. De tre sekvensernas gemensamma grenmatriser var inte bitidentiska. Det och den andra riggen räcker för att v32 inte ska ersätta j10.
- Lägg inte till ännu en korrigering som enbart vinner på ett mått. Nästa kandidat ska samtidigt klara originalrigg och oförändrad grenpose, hud- och kontaktkrav, samt visuell granskning av skuldra/nacke i 4626/19. Kör hela grinden och den riktiga webbvyn innan förändringen används.

Råresultat och körbara diagnostikskript finns bredvid rapporten. V32 är en lokal granskningsmodell, inte en release.
