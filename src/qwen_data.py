"""Natural-language teaching data. Fictional people only. Last declarative and last question of every relation are held out,
as are 4 whole relations, 20% of values and all test names."""
import random
C=dict(
city="London Paris Tokyo Berlin Madrid Rome Vienna Dublin Oslo Cairo Delhi Sydney Boston Chicago Seattle Denver Toronto Lima Athens Prague".split(),
job="teacher doctor lawyer baker farmer pilot nurse chef painter dentist writer banker singer actor judge engineer plumber sailor miner tailor".split(),
animal="dog cat horse rabbit snake parrot turtle fish lizard goat pig duck mouse owl spider fox bear wolf frog cow".split(),
food="pizza pasta rice soup salad bread cheese chicken steak curry cake chocolate fruit eggs beans corn fish honey ice nuts".split(),
color="red blue green yellow purple orange black white pink brown gray gold silver".split(),
sport="football tennis golf hockey boxing swimming running chess rugby baseball basketball cricket skiing cycling climbing surfing wrestling yoga dancing sailing".split(),
instrument="piano guitar violin drums flute trumpet harp cello organ banjo".split(),
language="French Spanish German Italian Russian Chinese Japanese Arabic Greek Turkish Hindi Korean Dutch Polish Swedish Latin".split(),
drink="coffee tea milk juice water beer wine soda whiskey lemon".split(),
month="January February March April May June July August September October November December".split(),
metal="iron copper gold silver steel lead tin zinc aluminum nickel".split(),
vehicle="car bike truck bus boat train plane van motorcycle taxi".split())
R=[  # category, declaratives, questions
("city",["{n} lives in {v}.","The city where {n} lives is {v}.","{v} is what {n} calls home these days."],["Which city does {n} live in?","Where does {n} live?","If I wanted to visit {n} at home, which city would I go to?"]),
("job",["{n} works as a {v}.","The job {n} has is {v}.","For a living, {n} is a {v}."],["What is {n}'s job?","What does {n} work as?","How does {n} earn a living?"]),
("animal",["{n} has a pet {v}.","The pet {n} owns is a {v}.","At home, {n} looks after a {v}."],["What pet does {n} have?","Which animal does {n} own?","What kind of animal is waiting for {n} at home?"]),
("food",["{n}'s favorite food is {v}.","The food {n} loves most is {v}.","Nothing makes {n} happier than eating {v}."],["What is {n}'s favorite food?","Which food does {n} love most?","What should I cook if {n} comes to dinner?"]),
("color",["{n}'s favorite color is {v}.","The color {n} likes best is {v}.","{n} prefers {v} over every other color."],["What is {n}'s favorite color?","Which color does {n} like best?","What color should I pick for a gift to {n}?"]),
("sport",["{n} plays {v} every weekend.","The sport {n} does is {v}.","On weekends you will find {n} busy with {v}."],["Which sport does {n} play?","What sport does {n} do?","What does {n} do for exercise?"]),
("instrument",["{n} plays the {v}.","The instrument {n} plays is the {v}.","In the band, {n} is on the {v}."],["Which instrument does {n} play?","What instrument does {n} play?","What would {n} bring to a band rehearsal?"]),
("language",["{n} speaks {v} at home.","The language {n} speaks at home is {v}.","{n} grew up speaking {v}."],["Which language does {n} speak at home?","What language does {n} speak?","In what language should I greet {n}?"]),
("drink",["{n} drinks {v} every morning.","The morning drink of {n} is {v}.","{n} never starts the day without {v}."],["What does {n} drink every morning?","Which drink does {n} have in the morning?","What should I pour for {n} at breakfast?"]),
("month",["{n} was born in {v}.","The birth month of {n} is {v}.","{n} celebrates a birthday every {v}."],["In which month was {n} born?","What is the birth month of {n}?","When should I send {n} a birthday card?"]),
("vehicle",["{n} drives a {v} to work.","The vehicle {n} uses is a {v}.","{n} gets to work by {v}."],["What vehicle does {n} use to get to work?","How does {n} travel to work?","What would I see {n} arriving in?"]),
("city",["{n} was born in the city of {v}.","The birthplace of {n} is {v}.","{n} came into the world in {v}."],["In which city was {n} born?","What is the birthplace of {n}?","Which city is on {n}'s birth certificate?"]),
# held-out relations
("metal",["{n} collects objects made of {v}.","The metal {n} collects is {v}.","{n}'s shelves are full of things made from {v}."],["Which metal does {n} collect?","What metal are {n}'s collected objects made of?","What metal would {n} like to receive?"]),
("animal",["{n} is afraid of any {v}.","The animal {n} fears is the {v}.","{n} runs away at the sight of a {v}."],["Which animal is {n} afraid of?","What animal does {n} fear?","What animal should be kept away from {n}?"]),
("job",["{n}'s mother is a {v}.","The job of {n}'s mother is {v}.","{n} was raised by a mother who worked as a {v}."],["What is the job of {n}'s mother?","What does {n}'s mother work as?","How did {n}'s mother earn a living?"]),
("color",["{n}'s front door is painted {v}.","The color of {n}'s front door is {v}.","Look for a {v} front door to find {n}'s house."],["What color is {n}'s front door?","Which color is the front door of {n}?","Which color door do I knock on to see {n}?"])]
NTR=12
A="Bra Cor Del Fen Gar Hal Jor Kel Lan Mar Nor Pel Quin Ros Sel Tam Ul Vor Wen Yar Zan Bel Dor Eld".split(); B_="vin dric mina reth lia dan sha wick ton nell bert gard mund rick stra vane lyn dell mer fred".split()
def name(rng,test):
    while True:
        a,b,c,d=(rng.randrange(len(A)),rng.randrange(len(B_)),rng.randrange(len(A)),rng.randrange(len(B_)))
        if ((a*7+b*3+c*5+d)%5==0)==test: return f"{A[a]}{B_[b]} {A[c]}{B_[d]}"
def held_value(c,i): return i%5==4
PRE=["","","","Just so you know, ","Remember this: ","By the way, "]
def decl(rng,r,n,v,held=False,cor=False):
    t=R[r][1]; s=(t[2] if held else t[rng.randrange(2)]).format(n=n,v=v); return ("Actually, that was wrong. " if cor else rng.choice(PRE))+s
def ques(rng,r,n,held=False): q=R[r][2]; return (q[2] if held else q[rng.randrange(2)]).format(n=n)
# Extra TRAINING phrasings (condition RICH=1). Written without paraphrasing the held-out scenario questions; held-out items are unchanged.
import os
RICH=os.environ.get("RICH","0")=="1"
X={0:(["{n} has a house in {v}.","{v} is where {n} lives.","{n} moved to {v} and still lives there.","You can find {n}'s home in {v}."],["What city is {n} living in now?","{n}'s home is in which city?","Tell me the city {n} lives in.","Do you know where {n}'s house is?","In what place does {n} reside?","Name {n}'s current city."]),
1:(["{n} is employed as a {v}.","{n} is a {v} by profession.","{v} is {n}'s job.","{n} got hired as a {v}."],["What is {n}'s profession?","What kind of job does {n} have?","Tell me {n}'s occupation.","What is {n} employed as?","If I ask {n} about work, what job would come up?","{n} goes to work as what?"]),
2:(["{n} keeps a {v} as a pet.","{n}'s pet is a {v}.","{n} adopted a {v}.","A {v} belongs to {n}."],["What is {n}'s pet?","Tell me what pet {n} keeps.","What sort of pet did {n} adopt?","{n} takes care of which animal?","What animal belongs to {n}?","Name the animal {n} keeps as a pet."]),
3:(["{n} loves eating {v}.","{v} is {n}'s favorite thing to eat.","{n} likes {v} more than any other food.","For {n}, the best food is {v}."],["What does {n} like to eat most?","Tell me {n}'s favorite dish.","What food would {n} choose above all others?","What is the best food according to {n}?","If {n} orders at a restaurant, what will it be?","Name the food {n} enjoys most."]),
4:(["{v} is {n}'s favorite color.","{n} loves the color {v}.","{n} thinks {v} is the best color.","Of all colors, {n} likes {v} most."],["What color does {n} love?","Tell me {n}'s preferred color.","Which color is {n}'s favorite?","If {n} paints a wall, which color will it be?","Name the color {n} likes most.","According to {n}, what is the best color?"]),
5:(["{n} is really into {v}.","{v} is the sport {n} practices.","{n} trains in {v}.","{n} joined a club for {v}."],["What sport is {n} into?","Tell me which sport {n} practices.","Which sports club did {n} join?","What sport does {n} train in?","On a free weekend, which sport is {n} doing?","Name {n}'s sport."]),
6:(["{n} is learning the {v}.","{v} is the instrument {n} plays.","{n} practices the {v} every day.","{n} owns a {v} and plays it well."],["What instrument is {n} learning?","Tell me the instrument {n} practices.","Which musical instrument does {n} own?","On stage, what is {n} playing?","What does {n} play in music class?","Name {n}'s instrument."]),
7:(["{v} is the language {n} speaks at home.","{n}'s mother tongue is {v}.","{n} talks to family in {v}.","The first language of {n} is {v}."],["What is {n}'s mother tongue?","Tell me {n}'s first language.","Which language does {n} use with family?","What is {n}'s native language?","If {n} calls home, which language is used?","Name the language {n} grew up with."]),
8:(["{v} is what {n} drinks in the morning.","{n} has {v} every morning.","Each morning {n} makes some {v}.","{n}'s usual morning drink is {v}."],["What is {n}'s morning drink?","Tell me what {n} drinks after waking up.","What does {n} make to drink each morning?","Which drink starts {n}'s day?","After getting up, what does {n} drink?","Name {n}'s usual morning drink."]),
9:(["{n}'s birthday is in {v}.","{v} is the month {n} was born.","{n} has a birthday in {v}.","{n} came into the world in the month of {v}."],["What month is {n}'s birthday?","Tell me the month {n} was born in.","{n}'s birthday falls in which month?","During which month does {n} turn a year older?","Which month do we celebrate {n}?","Name {n}'s birth month."]),
10:(["{n} goes to work by {v}.","{v} is how {n} gets to work.","{n} takes a {v} to the office.","{n} commutes by {v}."],["How does {n} commute?","Tell me how {n} gets to the office.","What does {n} take to work?","Which vehicle does {n} commute with?","What does {n} use for getting to work?","Name the vehicle {n} takes to work."]),
11:(["{n}'s birthplace is {v}.","{v} is the city where {n} was born.","{n} was born in {v}.","{n} is originally from {v}, born there."],["Where was {n} born?","Tell me the city where {n} was born.","What is {n}'s city of birth?","{n} is originally from which city?","In what city did {n}'s life begin?","Name {n}'s birthplace."])}
WQ=["{q}","{q}","{q}","Quick question: {q}","Hey, {q}","I forgot, {q}","{q} Please answer briefly."]
def decl(rng,r,n,v,held=False,cor=False):
    t=R[r][1]; o=t[:2]+(X[r][0] if RICH and r in X else []); s=(t[2] if held else rng.choice(o)).format(n=n,v=v); return ("Actually, that was wrong. " if cor else rng.choice(PRE))+s
def ques(rng,r,n,held=False):
    q=R[r][2]; o=q[:2]+(X[r][1] if RICH and r in X else []); s=(q[2] if held else rng.choice(o)).format(n=n); return s if held or not RICH else rng.choice(WQ).format(q=s)
