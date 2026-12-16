"""What the writer returns reads as a message to a person: source links the
model leaves in brackets are taken out, the rest is kept as written."""

from __future__ import annotations

from app.agents.message_writer.agent import Message, clean


def test_bracketed_source_links_are_removed_from_the_message():
    written = Message(
        subject="Hello",
        body="Hi Ali,\n\nI saw that 4impact backs tech4good ventures [https://www.4impact.vc/about-us].\n\nThanks",
    )
    assert (
        clean(written).body == "Hi Ali,\n\nI saw that 4impact backs tech4good ventures.\n\nThanks"
    )


def test_a_plain_link_in_the_sentence_stays():
    written = Message(subject="Hi", body="Our demo is at https://waivs.ai if useful.")
    assert clean(written).body == "Our demo is at https://waivs.ai if useful."
