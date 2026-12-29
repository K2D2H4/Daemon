"""The window `evals/desktop_driver_live.py` drives: four buttons, one more that offers
accessibility no press, a text field and a password field, and a log of what really
reached them.

    python3 evals/fixtures/desktop_window.py --log /tmp/fixture.jsonl

One JSON line per event: {"event": "ready"}, {"event": "press", "name": ...},
{"event": "text", "value": ...}. For the password field only that it changed and its
length, never its content.

`--at X Y` puts the window's top left at that point of the global space CGEvent uses
(the main display's top left is 0 0), so on any display.
"""

from __future__ import annotations

import argparse
import json

import objc
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyRegular,
    NSBackingStoreBuffered,
    NSButton,
    NSColor,
    NSMakeRect,
    NSMenu,
    NSMenuItem,
    NSRectFill,
    NSScreen,
    NSSecureTextField,
    NSTextField,
    NSView,
    NSWindow,
    NSWindowStyleMaskTitled,
)
from Foundation import NSObject

TITLE = "Daemon desktop fixture"
BUTTONS = (  # the labels and colours of evals/voice_desktop_control_spike.py
    ("취소", (120, 124, 134)),
    ("저장", (46, 160, 67)),
    ("내보내기", (37, 99, 235)),
    ("공유", (234, 120, 20)),
)
POINTER_ONLY = "미리보기"  # a button to accessibility, but only the pointer works on it
SECRET = "fixture-secret"  # already in the password field, so a leak would show


class PointerOnly(NSView):
    def isAccessibilityElement(self):
        return True

    def accessibilityRole(self):
        return "AXButton"

    def accessibilityLabel(self):
        return POINTER_ONLY

    def drawRect_(self, rect):
        NSColor.systemPurpleColor().setFill()
        NSRectFill(rect)

    def mouseDown_(self, _event):
        self.log.write(event="press", name=POINTER_ONLY)


class Fixture(NSObject):
    def initWithLog_(self, path):
        self = objc.super(Fixture, self).init()
        self._path = path
        return self

    @objc.python_method
    def write(self, **event):
        with open(self._path, "a", encoding="utf-8") as log:
            log.write(json.dumps(event, ensure_ascii=False) + "\n")

    @objc.python_method
    def build(self, at):
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 520, 200), NSWindowStyleMaskTitled, NSBackingStoreBuffered, False
        )
        self.window.setTitle_(TITLE)
        content = self.window.contentView()
        for index, (label, rgb) in enumerate(BUTTONS):
            button = NSButton.buttonWithTitle_target_action_(label, self, "pressed:")
            button.setFrame_(NSMakeRect(20 + index * 122, 20, 112, 32))
            red, green, blue = (part / 255 for part in rgb)
            button.setBezelColor_(
                NSColor.colorWithSRGBRed_green_blue_alpha_(red, green, blue, 1.0)
            )
            content.addSubview_(button)
        pointer_only = PointerOnly.alloc().initWithFrame_(NSMakeRect(20, 166, 112, 26))
        pointer_only.log = self
        content.addSubview_(pointer_only)
        self.text = NSTextField.alloc().initWithFrame_(NSMakeRect(20, 130, 480, 28))
        self.secure = NSSecureTextField.alloc().initWithFrame_(NSMakeRect(20, 80, 480, 28))
        self.secure.setStringValue_(SECRET)
        for field in (self.text, self.secure):
            field.setDelegate_(self)
            content.addSubview_(field)
        # AppKit counts up from the bottom of the main display, which is the first one.
        main_height = NSScreen.screens()[0].frame().size.height
        self.window.setFrameTopLeftPoint_((at[0], main_height - at[1]))

    def pressed_(self, sender):
        self.write(event="press", name=str(sender.title()))

    def controlTextDidChange_(self, note):
        if note.object() is self.secure:
            self.write(event="secure", length=len(self.secure.stringValue()))
        else:
            self.write(event="text", value=str(self.text.stringValue()))

    def applicationDidFinishLaunching_(self, _note):
        self.window.makeKeyAndOrderFront_(None)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.write(event="ready")


def _menu() -> NSMenu:
    """cmd+a reaches a text field only through a menu item that has it."""
    bar, edit = NSMenu.alloc().init(), NSMenu.alloc().initWithTitle_("Edit")
    edit.addItemWithTitle_action_keyEquivalent_("Select All", "selectAll:", "a")
    for submenu in (NSMenu.alloc().init(), edit):  # the first is the application's own
        item = NSMenuItem.alloc().init()
        item.setSubmenu_(submenu)
        bar.addItem_(item)
    return bar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", required=True)
    parser.add_argument("--at", nargs=2, type=int, default=(400, 400), metavar=("X", "Y"))
    args = parser.parse_args()
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    app.setMainMenu_(_menu())
    fixture = Fixture.alloc().initWithLog_(args.log)
    fixture.build(args.at)
    app.setDelegate_(fixture)
    app.run()


if __name__ == "__main__":
    main()
