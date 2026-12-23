"""Bellweather's perpetual almanac. Only date and extension enter the simulation."""

from datetime import date

LIVES = (
    "Dorothy keeps the exchange running. You trust Sam with a secret, except a good one. You're saving for opera tickets.",
    "You mend clocks for neighbors. Mabel saves you the heel of the pie. You owe Dorothy a waltz lesson and look forward to the bandstand reopening.",
    "You save Sam the heel of the pie. Frank owes you a coffee urn gasket. You want a booth of your own at the fair.",
    "You rely on Frank for straight answers. You still owe Reginald an apology over the hedge. You're training for the parade.",
    "You tend bar and fix machinery on the side. Briggs asks your advice. Find Mabel an urn gasket before fishing season.",
    "Dorothy screens your oddest requests. You're collecting sounds for a mystery broadcast and waiting on a parcel of jazz records.",
    "On your afternoon off you catalogue first editions at Finch's bookstore. You await an apology from Briggs and an auction of silver spoons.",
)
# Four days per episode. No future developments enter the prompt.
STORIES = (
    "The diner icebox sings in B flat|Frank suspects a loose tray|Artie records it for a station break|The tray is fixed but listeners want an encore",
    "A parcel of left gloves arrives at Finch's|A pencilled P points to the post office|The postman produces the right gloves|Finch gives a pair away with each atlas",
    "Briggs signs up eight ballplayers|A ninth insists on playing in a skirt|She pitches a shutout in practice|The club votes her captain",
    "Dorothy gets a call for the old creamery|Another caller asks for butter at midnight|A transposed ad turns up in the paper|The creamery sends Dorothy a pound of butter",
    "A dog rides the noon bus alone|The driver finds a transfer on its collar|Two families claim the passenger|The dog now has weekends at the lake",
    "Sam's clock strikes thirteen|Three neighbors set watches by it|The bank opens an hour early|Sam repairs it and the teller misses the quiet",
    "An unsigned request for Stardust arrives|Artie finds it folded like a boat|The ferry pilot waves a paper boat|Artie dedicates the record to the river",
    "Mabel finds a pearl in the sugar bowl|The choir checks every necklace|Earl admits losing a shirt button|Mabel frames it as the diner diamond",
    "The bandstand leans west|Briggs orders a survey|A bass drum rolls east in rehearsal|Frank levels the benches and leaves the stage alone",
    "A library card turns up in a first edition|Reginald traces it to a judge|The judge returns a book forty years late|His fine pays for a reading lamp",
    "The tavern orders twelve stools|Twelve footstools arrive|Customers bring their own chairs|Frank keeps two for the checkers table",
    "A pumpkin blocks the depot door|Its owner demands a passenger ticket|The porter offers a freight rate|It travels as the conductor's lunch",
    "Dorothy hears a canary on an open line|The bird whistles the six o'clock news|Artie recognizes his old station jingle|The bird wins a spot before the weather",
    "A barber offers free trims for twins|Two identical hats appear in line|The twins turn out to be cousins|The barber settles for trimming one mustache",
    "A map behind the diner menu shows an X|Sam measures twelve paces from the grill|A loose tile reveals a recipe|Earl puts the forgotten pie back on special",
    "The mayor's parade sash shrinks|Briggs tries steam|A tailor suggests a junior marshal|The smallest scout leads the parade",
    "Finch advertises a silent auction|Artie offers to broadcast it|He rigs a microphone beside the pencils|The sound of the winning bid sells a box of pencils",
    "A suitcase of postcards turns up at the depot|All are addressed to Bellweather|Dorothy sorts them by handwriting|The school mounts a travel exhibit",
    "Frank invents a self-stirring cup|It walks across the bar|Mabel supplies a rubber coaster|Frank sells the coaster and shelves the cup",
    "A streetlamp blinks in threes|Artie claims a coded message|Sam spots a moth in the relay box|The moth becomes the night show's mascot",
)


def episode(day):
    index, stage = divmod((day - date(1955, 1, 1)).days, 4)
    steps = STORIES[index % len(STORIES)].split("|")
    return ". ".join(steps[: stage + 1]) + "."


def context(day, dial, budget):
    if budget <= 0:
        return ""
    text = (
        f"Bellweather, a small American town with a mid-century exchange. {LIVES[dial]} "
        "Mention only if natural. Keep the facts straight, but give your own opinion. "
        f"Town news in order: {episode(day)} "
        f"Previous episode: {episode(date.fromordinal(day.toordinal() - 4))}"
    )
    # UTF-8 byte count is a conservative upper bound for byte-pair tokens.
    return text.encode()[:budget].decode(errors="ignore")
