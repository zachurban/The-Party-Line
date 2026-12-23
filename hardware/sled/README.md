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

V2 was designed for a phone powered by a cable. It has no mount for the PiSugar
3 Air, which sits underneath the Pi, so check the height under the Pi before
printing. The post height is `rise` in the OpenSCAD file (5 mm).
