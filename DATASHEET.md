# Datasheet: Lebanese code-switched messages

Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr

## Motivation
- **Purpose:** to train and evaluate language identification for short Lebanese messages, where
  people switch between Arabic script, Arabizi (Lebanese Arabic in Latin letters and digits),
  French and English, often inside one message.
- **Created by:** Jason Bader and Imad El Murr, for the course project.

## Composition
- **Size:** 578 messages from 28 volunteer writers (9 to 50 messages per writer).
- **File:** `data/messages.csv`, UTF-8, one message per row.

| Column | Meaning |
| --- | --- |
| `id` | Message number |
| `text` | The message as the volunteer typed it |
| `label` | Language of the content: `arabic`, `arabizi`, `english`, `french` or `mixed` |
| `prompt_tag` | The language the form asked for |
| `writer` | Anonymous writer id (`vol_01` to `vol_28`) |

- **Labels:**

| Label | Messages |
| --- | --- |
| Arabizi | 174 |
| Mixed | 134 |
| English | 132 |
| French | 83 |
| Arabic script | 55 |

- **No personal data:** writers are identified only by an anonymous id. No names, phone
  numbers or emails are kept.

## Collection
- Volunteers filled in an online form that asked them to write everyday messages in a given
  language (Arabic script, Arabizi, French, English, or a mix), as they would text a friend.
- Every volunteer gave consent for the messages to be used and shared under CC BY 4.0.

## Labelling and cleaning
- The label describes what was actually written, not what the form asked for. The two
  disagree for 89 messages, which were relabelled by reading them. For example, one volunteer
  wrote every answer in Arabizi whatever the prompt asked.
- 4 rows that contained no real message in any language were removed.
- At load time, the code lowercases the text, replaces emojis with spaces and drops links
  (`clean_text` in `arabizi/data.py`). The CSV itself keeps the raw text.

## Intended use and limits
- **Intended use:** research and teaching on language identification and code-switching.
- **Splits:** always split by writer, never by message, so a model is tested on people it has
  never seen (`WriterSplitter` in `arabizi/data.py`).
- **Limits:** the writers are few, mostly young and mostly Beirut-based, so the data does not
  represent every Lebanese region, age group or way of writing Arabizi. Messages were written
  for a form, not taken from real chats. Arabic script and French are the smallest classes.

## Licence
CC BY 4.0. Cite the repository when you use the data.