Two actual predictions from the selected experiment-4 model, epoch 19, rendered in MuseScore.

*_reference_image.png: original staff image read by the model.
*_model_musescore.png: model MusicXML opened and rendered by MuseScore.
*_reference_musescore.png: reference XML rendered by MuseScore.
*_model.musicxml and *_reference.musicxml: editable MuseScore inputs.

These are selected successful validation examples, not representative accuracy evidence.
Different spacing or line wrapping in MuseScore does not by itself indicate a recognition error.

Export convention: half-flat keys retain -0.44/slash-flat, while standalone half-flat note tokens export as -0.5. MuseScore can therefore draw a different half-flat glyph from the source. Token accuracy measures the accidental category, not exact tuning in cents or identical engraving.
