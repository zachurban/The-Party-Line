# 3D-printed sled

Holds the Raspberry Pi Zero 2 W and six two-slot lever connectors on the metal
base plate of a Western Electric 500 telephone. The sled is 100 × 80 mm and
7.4 mm tall.

![Layout: the Pi at the rear, four connectors by the hook switch, two in a separate holder, and the power and handset cable paths](Cellmate-V2-Layout.png)

| File | What it is |
|---|---|
| `V2-sled.stl` | The sled: Pi posts and pockets for connectors 1-4. Print one |
| `V2-pair.stl` | Separate holder for connectors 5 and 6. Print one |
| `V2-sample.stl` | A single pocket, to test the fit of your connectors first |
| `Cellmate-V2.scad` | OpenSCAD source; set `part` to `sled`, `pair` or `sample` |
| `Cellmate-V2-Fit.pdf` | Full-size paper template and assembly steps. Print at actual size and check the 50 mm bar |

## Printing

Print flat with 0.2 mm layers, 3 walls and no supports. PLA works.

1. Print `V2-sample.stl` and try a connector in it. If the fit is wrong, change
   `bay` (width) or `depth` in the OpenSCAD file.
2. Cut out the paper template and check it in the phone with the cables attached.
3. Print the sled and the pair holder.

## Assembly

Work with the power disconnected.

* Tap the four 2.2 mm post holes for M2.5 × 6 mm screws, and screw the Pi down.
* Put the microSD card in before fitting the small holder; it blocks the slot.
* Hold the connectors and the small holder down with thin removable tape.
* Run zip ties through the slots to hold the power and handset cables.
* Work the hook a few times, and check that no wire touches its spring or gets
  pinched when the shell goes back on.

## Battery

The sled was drawn for a phone powered by a cable, but a battery fits without
changing it: the PiSugar 3 Air mounts under the Pi, and the battery goes in the
open space under the dial.

![Side view with the cover off: a flat silver battery on the base plate under the tilted dial, and the Pi stacked on the PiSugar board at the back of the orange sled](../../docs/images/battery-under-dial.jpg)

> **Check the polarity before you plug in the battery.** The Adafruit #328 used
> here has its plug wired the opposite way to the PiSugar 3 Air. Plugged in as
> sold, it can destroy the board. Match red to **+** and black to **−** on the
> board's own markings, and confirm with a multimeter. If yours is reversed, use a
> JST-PH adapter that swaps the wires. Label the battery so nobody plugs it into
> something else later.

1. With no power connected, mount the PiSugar under the Pi with its screws. Its
   spring pins must touch the solder joints under the header, at the microSD end.
2. Raise the pair above the sled's posts on four M2.5 standoffs, so the PiSugar and
   its battery plug clear the plastic. The ones in the photo measure about 7.5 mm;
   8 mm is the nearest common size. Check that the shell still closes.
3. Lay the battery flat on the base plate under the dial. Put thin foam or
   insulating tape under it and along any metal edge or rivet it could rub on, and
   fix it so it can't slide.
4. Run the battery wires back to the PiSugar, clear of the hook arm and its spring.
5. Turn the dial and work the hook before closing the shell. Nothing should press
   on the battery.

Charge through the PiSugar's USB-C port, not the Pi's own power port. Stay nearby
for the first charge. Stop using any battery that is swollen, dented or gets hot.
