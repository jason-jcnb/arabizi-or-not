# Datasheet: Lebanese code-switched messages

Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr

## In five lines
- **Source:** messages written by volunteers for this project, through an online form.
- **Consent and licence:** consent was required to fill in the form. The data is under CC BY 4.0.
- **Size:** 578 messages from 28 writers, 9 to 50 messages each.
- **Labelling:** we read every message and labelled the language it contains, not the one the form asked for.
- **Main limitation:** few writers, mostly aged 18 to 27 and mostly from Mount Lebanon.

## The file
`data/messages.csv`, UTF-8, one message per row.

| Column | Meaning |
| --- | --- |
| `id` | Message number |
| `text` | The message as the volunteer typed it |
| `label` | Language of the content: `arabic`, `arabizi`, `english`, `french` or `mixed` |
| `prompt_tag` | The language the form asked for |
| `writer` | Anonymous writer id, `vol_01` to `vol_28` |

| Label | Messages |
| --- | --- |
| Arabizi | 174 |
| Mixed | 134 |
| English | 132 |
| French | 83 |
| Arabic script | 55 |

## Collection
The form described an everyday situation and a language, for example "[FR] Say the queue is very
long". Volunteers answered as they would text a friend.

## Labelling and cleaning
- A message is Mixed when it combines two of the four languages. One English or French word inside
  an Arabizi message is enough.
- 89 of the 578 labels differ from the requested language. One volunteer accounts for 37 of them:
  they answered almost every prompt in Arabizi.
- We removed 4 answers that contained no language: one was only laughter and three were typed on the
  wrong keyboard layout.
- The CSV keeps the raw text. `clean_text` in `arabizi/data.py` lowercases it, replaces emoji with
  spaces and drops links when the data is loaded.

## Privacy
We do not store names, phone numbers or emails of the writers. A few messages mention a first name
or a place inside the text, because the volunteers wrote it there.

## Using the data
- Split by writer, never by message, so that a model is tested on people it has not seen
  (`WriterSplitter` in `arabizi/data.py`).
- The messages answer prompts, so they are more alike than real chats.
- The labels were not checked with a measured agreement between two annotators.
- Arabic script and French are the smallest classes.

## Licence
CC BY 4.0. Please cite this repository if you use the data.
