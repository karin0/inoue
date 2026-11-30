# Sessions

This document covers the life of a session in `inoue/ai/session.py`: its
directory, its forks, its idle period, its compactions and the stop of inoue.

Each chat or topic has one session, recorded in the `AiSession` table, and the
guest messages of a chat share one of their own, since a guest answer takes a
system prompt and tools of its own. The sessions of a chat other than the
private chat of `USER_ID` with the bot run in `assets/ai_chats/<chat id>` until
`/clear` gives another directory, so that a turn without the shell reaches only
the files of its own chat.

## Forks

`/fork` copies the session into a new topic.

`/btw`, the `pre-compact` turn and a task that Claude sets with `ephemeral` each
run a turn in a fork that writes a transcript of its own, so what the turn reads
stays out of the context of the session. The turn of such a task hands its
result over in files, in the chat, or in another task.

## Idle sessions

The prompt cache holds a context for an hour. A session of the private chat
wakes for a turn each time it has been idle for most of that hour, while the
cache still holds its context, until `/agents` stops it. A session of another
chat compacts its context then and closes, so the next turn resumes from the
summary, if the context is large enough that reading it uncached would cost more
than losing its detail.

Each turn starts the idle period from the latest request that renewed the
cache, so a turn whose requests all failed keeps the period that it found. When
that period has already ended and an error of the API server ended the turn,
such as an overload that outlasted the retries of the CLI, the period ends at
once while the cache still holds the context, so a wake runs again before the
cache expires. Otherwise the period starts at the end of the turn.

The `AiSession` table keeps when the idle period of each open session ends. A
restart arms the period again, so a period that ended while inoue was stopped
ends at once, and leaves the session closed until its next turn when the cache
expired in that time. A wake or a compaction stores the next period when it
starts, since its first request renews the cache, so a session that dies in one
wakes or compacts again when that period ends. A wake or a compaction whose
period ends while inoue stops runs once inoue starts, since the stored period
has ended.

Claude Code resumes a session with the system prompt and the tool definitions of
its start or of its last compaction, so a restart that changes them keeps the
cache. It announces each tool that the session gains, and the loss of a tool
only after it announced that tool, so a tool of those definitions that a restart
removes stays in them, and a call of it fails until the next compaction or
`/clear`. A restart that changes the model loses the cache, and the restored
period reads the context uncached once, as the next turn would.

## Compactions

Every compaction summarizes the chat under headings that inoue gives through a
PreCompact hook in place of Claude Code's headings for coding, and the summary
lists each answered message with its id, so a later turn can read the message
again through the chat tools.

The summary comes from an inference that runs no tool, and no session can resume
the messages before a compaction, so in the session of an agent the hook first
runs the `pre-compact` turn in a fork of the session, which resumes the context before
the compaction and never compacts.

## Stops

The drain of a stop (`drain`) lets the turns, wakes and compactions that run
end, and starts none from then on. Each session that would start a turn leaves
its events to the next start instead: those in the database, such as the
messages, reactions and tasks of the private chat and the messages of channels,
run once inoue starts, and the status message of each message says so, while
those in memory, such as a message of another chat, a guest message or a
`notify` of a page, end with an error, since the stop loses them. `/compact`,
`/fork` and the Wake of `/agents` start nothing either. The floors that the
members of this bot hold go back once their turns end, and the bot asks for no
floor while it drains.
