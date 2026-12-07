import { asset } from "../lib/assets";

const QUESTIONS = [
  "Which cities breathe the cleanest air, which breathe the worst, and how wide is that gap?",
  "How does air quality swing from season to season, and when is the worst of it?",
  "How much do temperature, wind, and rain actually move pollution around?",
  "Which pollutants tend to spike together, and which go their own way?",
  "Can a day's air-quality category be called ahead of time from its weather and conditions?",
  "Do the cities with dirtier air also report higher rates of asthma and COPD?",
  "In a typical year, how many days does a city spend under unhealthy air?",
  "Do wildfire seasons leave a mark on fine-particle levels across the whole country?",
  "Do different parts of the country carry their own recognizable air-quality signatures?",
  "Which mix of conditions gives the clearest early warning of a bad-air day?",
];

const ANSWERS = [
  "Miami and Wichita had the cleanest air of the fifty with an average daily AQI of about 50, which is right on the line between Good and Moderate. Omaha, Portland and Tucson were close behind. The worst were Los Angeles and Riverside at about 79, then New York, Salt Lake City, Philadelphia and Atlanta all above 71. So the gap from top to bottom is about 29 points. That does not sound like a lot but it shows up very clearly over a year. Miami had 216 Good days out of 366 and Los Angeles had exactly one.",
  "Summer is the worst of it. The average AQI in summer was about 68 against 58 to 62 for the other seasons and 10 percent of summer days went above 100 against 3 percent in winter. July was the single worst month and November the cleanest. But it is not one problem moving up and down. Ozone forms from heat and sunlight so it peaks in spring and summer, while soot is highest in winter when cold still air traps it close to the ground. Summer comes out worst overall since ozone is what pushes the most days over 100.",
  "Wind matters the most of the three. On the windiest quarter of days only 2.4 percent went above 100 against 9.8 percent on the calmest quarter and the average AQI was about 14 points lower. Heat pushes the other way. The hottest quarter of days had six times as many bad days as the coldest. Rain helps but a lot less, a rainy day averaged about 58 against 63 for a dry one. But all of the weather together only explains somewhere between 17 and 27 percent of the ups and downs from one day to the next. So the weather does matter but it is not the whole story.",
  "Everything that comes out of an engine or a chimney tends to rise together. Fine soot, nitrogen dioxide, carbon monoxide and sulphur dioxide all climb on the same days, mostly cold and still ones and coarse dust follows the fine soot closely. Ozone goes its own way and actually moves the opposite way to most of them. Nothing lets it out directly, it forms when sunlight works on exhaust, so it is highest on hot bright afternoons when the soot is often lower. Which means there are really two kinds of bad air day, a cold stagnant one and a hot suny one.",
  "Partly. Just guessing Moderate every day is right 63 percent of the time and the best predictions using only the weather, the season and where the city is were right 72 percent of the time. That is a real improvement but the bad days are the hard part. When the predictions are set up to be right as often as possible they only catch about one in four of the days above 100. When they are set up to care about the bad days they catch about seven in ten but raise about three false alarms for every real one. So the weather can give a useful heads up but not a reliable call.",
  "This one could not really be answered with this data. Comparing each city's air with its asthma and COPD rates shows no clear link and if anything the cities with more soot had slightly lower rates. The group of cities with the dirtiest air, mostly the big coastal metros, had the lowest asthma rate at 9.8 percent and the lowest COPD rate at 5.2. That does not mean dirty air is harmless. The health numbers are one rate for a whole county and they are shaped by smoking, age, income and access to a doctor or health services, none of which are available in the data being used for this project. COPD also builds up over decades while the air data covers one year. Answering it properly would need health numbers by neighborhood and over many years.",
  "The average city spent 22 days of the year above 100 on the AQI, so about three weeks and the middle city spent 18. Every one of the fifty cities had at least one and 15 of them had 30 or more. Riverside had the most at 84 and Wichita the fewest with just 1. Most of those days were in the band called Unhealthy for Sensitive Groups, from 101 to 150, which is where people with asthma, kids and older adults are told to take care. Days above 150 where everyone is affected were rare, 94 out of all 18,300.",
  "There are signs of it but it could not be proven. The single biggest jump in fine particles came in the middle of July 2026, when the average across all fifty cities climbed over five days from about 9 to 26. But it did not hit the whole country. Cities around the Great Lakes and the Northeast like Detroit, Cleveland, Pittsburgh, Washington and Baltimore went to between 8 and 11 times their normal particle levels on the same day while every city in the West stayed normal. A whole region spiking together in the middle of summer looks a lot like smoke drifting in from far away. But the data has no column saying where smoke came from and it only covers one fire season, so this could not be confirmed. Answering it properly would need smoke or fire maps and several years of readings.",
  "Yes, pretty clearly. When the cities were sorted into groups using only their pollution, without being told where they are, the groups still landed in regions. The South and Southwest came out hot with high ozone, the Midwest, the Northeast interior and the Pacific Northwest came out windy and cleanest and the big coastal metros along with the Southwest basins carried the most soot and exhaust. The timing is different too. Fine particles peak in winter in the West but in summer in the East. Where a city is ended up counting for about a third of what the best predictions leaned on.",
  "Basically hot, calm and dry all at the same time. Days with an average temperature above about 24 C (75 F), a top wind speed under about 16 km/h (10 mph) and no real rain went above 100 about 22 percent of the time. Every other day did that about 4 percent of the time, so that mix makes a bad day roughly five times more likely. It is more likely again in summer and in the cities that already run dirty like Los Angeles, Riverside, New York and Atlanta. And on the other hand a windy day was close to a guarantee of breathable air.",
];

const SOURCES = [
  { name: "Open-Meteo Air Quality", detail: "Daily pollutant readings (PM2.5, PM10, ozone, NO2, SO2, CO and the US AQI) for 50 cities.", href: "https://open-meteo.com/en/docs/air-quality-api" },
  { name: "Open-Meteo Weather", detail: "Daily temperature, precipitation and wind for the same cities and dates.", href: "https://open-meteo.com/en/docs/historical-weather-api" },
  { name: "CDC PLACES", detail: "County-level adult asthma and COPD prevalence, joined to each city.", href: "https://www.cdc.gov/places/" },
];

const Introduction = () => {
  const scrollToOverview = () => {
    document.getElementById("overview")?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="text-[#1a1a1a] font-sans">
      {/* Hero */}
      <section className="min-h-screen flex flex-col justify-center items-center px-6 pt-28 pb-16 text-center bg-[#EBEBEB]">
        <div className="max-w-4xl mx-auto flex flex-col items-center gap-6">
          <h1 className="text-3xl md:text-4xl lg:text-5xl leading-[1.1] tracking-tight font-medium">
            Air Quality &amp; Respiratory Health
          </h1>
          <p className="text-lg md:text-xl text-gray-500 leading-relaxed max-w-2xl font-light">
            A full year of daily readings from fifty of America's biggest cities, and a look at what
            the weather, the seasons, and local health records reveal about the air people breathe.
          </p>
          <button
            onClick={scrollToOverview}
            className="mt-4 px-6 py-3 rounded-full border border-gray-300 hover:border-gray-900 hover:bg-[#1a1a1a] hover:text-white transition-all duration-300 text-sm font-medium tracking-wide uppercase"
          >
            Learn More
          </button>
          <figure className="mt-12 w-full max-w-4xl">
            <img
              src={asset("images/eda/07_geographic_map.png")}
              alt="Map of the fifty study cities shaded by average air quality"
              className="w-full rounded-2xl shadow-xl border border-gray-200 bg-white"
            />
            <figcaption className="text-sm text-gray-500 mt-3">
              The fifty cities in this study, placed on the map and shaded by how clean or dirty
              their air ran over the past year. Even at a glance, some regions clearly have it worse
              than others.
            </figcaption>
          </figure>
        </div>
      </section>

      {/* The Air People Breathe + Who It Affects (side by side) */}
      <section id="overview" className="bg-[#111111] text-gray-400 px-6 py-24">
        <div className="max-w-7xl mx-auto grid grid-cols-1 md:grid-cols-2 gap-16">
          <div>
            <h2 className="text-white text-3xl md:text-4xl font-medium tracking-tight mb-6">
              The Air People Breathe
            </h2>
            <div className="space-y-5 text-lg leading-relaxed font-light text-justify hyphens-auto">
              <p>
                Every breath pulls in whatever happens to be floating around that day. Most of the
                time that is harmless. On a bad day it can mean soot fine enough to slip deep into
                the lungs, ozone cooked up by sunlight and traffic, and the sharp leftovers of
                burning coal, gas, and diesel. The soot is the part that does the quiet damage,
                because particles that small slide past the body's defences instead of being caught
                in the nose and throat. Ozone is also strange, since nothing emits it directly and
                it only appears once sunlight starts working on exhaust fumes. 
                <br/><br/>
                The Air Quality Index combines all of these into a single number, that runs from a calm 
                green "Good" up to a dark red "Hazardous." This is the number most people see on weather apps. Behind
                it sit around 6 separate pollutants, each with its own sources and its own daily
                rhythm. The stakes are not small. The World Health Organization links air pollution,
                indoors and out, to roughly 7 million early deaths a year. That puts dirty air in
                the same category as smoking and poor diet, even though most people barely notice it
                until things get really worse visibly.
              </p>
            </div>
          </div>
          <div>
            <h2 className="text-white text-3xl md:text-4xl font-medium tracking-tight mb-6">
              Who It Affects
            </h2>
            <div className="space-y-5 text-lg leading-relaxed font-light text-justify hyphens-auto">
              <p>
                Bad air does not treat everyone the same. A healthy adult might shrug off a smoky
                afternoon while a child with asthma, an older neighbor, or someone with a weak heart
                ends up in urgent care. Children are hit harder than their size suggests, because
                they breathe faster than adults and spend more of the day outside which increases the risk. Outdoor workers
                have no real option to wait out a bad weather indoors. Stretched over years,
                polluted air tracks with asthma, COPD, heart disease, and shorter lives. The toll is
                not only counted in hospital visits either, since dirty air also shows up as missed
                school days, lost shifts, and worse sleep. 
                <br/><br/>
                Location piles on top of that. Homes placed next to freeways, ports, rail yards, and factories sit in the worst position, 
                so the heaviest load tends to fall on the neighborhoods with the least say in the
                matter. Two neighborhoods a few miles apart can breathe very different air on the
                same evening. That gap rarely shows up in a citywide average, which is part of why
                it goes unnoticed. Knowing when and where the air turns bad is the first real step
                toward fixing it.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* What shapes it + what's been done + what this project explores (one section) */}
      <section className="bg-[#EBEBEB] px-6 py-24">
        <div className="max-w-5xl mx-auto">
          <div className="mb-12 border-b border-gray-300 pb-6">
            <h2 className="text-4xl md:text-6xl font-medium tracking-tight">Context &amp; Approach</h2>
          </div>
          <div className="text-gray-600 text-justify hyphens-auto leading-relaxed text-lg">
            <p>
              <strong className="text-gray-900">What shapes air quality.</strong> Air quality lurches
              around from one day to the next, and the weather is usually pulling the strings. A
              cold, still winter morning can pin pollution to the ground for days under a lid of
              warmer air. A hot, sunny afternoon brews ozone. A stiff wind either scrubs a city clean
              or hauls wildfire smoke in from a state away, and a solid rain rinses the sky. Terrain
              adds its own twist, which is why a mountain valley and a coastal city can breathe
              nothing alike on the very same day.{" "}
              <strong className="text-gray-900">What has been done.</strong> None of this is
              uncharted. Agencies run monitoring stations, post live readings, and sound the alarm
              when the air turns dangerous, while health departments keep tabs on who ends up sick.
              There is no shortage of studies tying pollution to disease. What is harder to come by
              is a single place that sets the readings, the weather, and the health numbers next to
              each other and lets the patterns show themselves.{" "}
              <strong className="text-gray-900">What this project explores.</strong> That is the gap
              this project works at. It gathers a full year of daily air and weather readings for
              fifty major cities and lines them up against local rates of asthma and COPD. The goal
              is easy to say and harder to answer: pin down where the air is worst, when it slips,
              and whether the ordinary conditions of a given day can give any warning before it does.
            </p>
          </div>

          <div className="text-gray-600 text-justify hyphens-auto leading-relaxed text-lg mt-8">
            <p>
              <strong className="text-gray-900">Where the project has got to.</strong> The work so far has gone looking for the structure in the data before trying to predict
                anything with it. Sorting the fifty cities into groups without ever saying what a clean or
                a dirty city looks like gave groups that lined up with real geography, with a western group
                carrying a particle problem and a northern one that mostly does not. Bringing the nine daily
                measurements down to their main patterns then showed that they are not really nine separate
                things. A little over forty percent of everything that varies in this dataset is one single
                pattern, which is everything coming out of an engine or a furnace rising together on cold,
                still days with ozone and wind sitting on the other side of it. Rain turned out to be almost
                independent of everything else so a wet day is its own kind of day. None of those steps were
                shown the air quality ratings and yet when all 18,300 days got projectd onto one flat picture
                the official categories still sort themselves into a gradient across the frame. This was encouraging 
                because it meant there was some real structure there to work with.
            </p>
            <p className="mt-6">
              <strong className="text-gray-900">What the predicting is for.</strong> The next question is whether that structure is
                strong enough to be useful for anything, which is where the official ratings finally get
                used. Every prediction from here on takes the same question. Given only
                the weather for a day and where the city sits and none of the pollution readings the rating
                is worked out from, can the rating be called ahead of time? The short answer is partly. Just
                guessing Moderate every day is already right 63 percent of the time, the simplest approaches
                get to about 65 and a well tuned chain of yes or no questions about the weather gets to about
                69. So that is a real improvement and a modest one at the same time. The more interesting
                result is sitting underneath it. Almost every approach finds it difficult to find the rare hard days and
                the one that is right most often is not the one worth picking if the point is to warn somebody.
            </p>
            <p className="mt-6">
              <strong className="text-gray-900">How much the weather can tell.</strong> The next step drops the
                categories altogether and tries to predict the AQI number itself and that turns out to be
                the most direct measure yet on how much the weather can tell about the air. A straight line
                through the weather, the season and the location accounts for about 17 percent of the day to
                day variation and letting that line bend and combine columns raises it to about 27 percent.
                which means most of what makes one day dirtier than another is simply not in these columns.
                But whatever the line does say is pretty clear. Every extra km/h of wind takes almost a point off the
                predicted AQI and every extra degree of heat adds about 0.7 and winter carries something extra
                that the temperature alone does not explain. Asking the yes or no version as in will the air
                be Good or not agrees with the straight line on the direction of every single column. Which
                makes those effects much harder to just throw away as chance. After that hundreds of tiny
                chains of questions get built in a row with each one told to focus on the days the earlier ones
                got wrong. That made it the most accurate approach so far once every setting was chosen
                fairly. But only by under a point over a single well tuned chain. The better result is that a
                version allowed only one question at a time did worse than a single chain because one question
                cannot see conditions in combination and hot, calm and dry together is exactly what a bad air
                day looks like. Even with all its focus on the hard cases it still let almos every Unhealthy
                day through as Moderate which is the clearest sign yet that the worst days are driven by thigs
                like smoke and stagnant spells that ordinary weather columns cannot see coming.
            </p>
            <p className="mt-6">
              <strong className="text-gray-900">Where it ended up.</strong> The last two approaches build on
                that same idea of many small chains of questions in a row but each new one is told exactly how
                far off the ones before it still are and not just whether they were right or wrong. Both of
                them landed in the same place, right about 72 percent of the time, which is nine points better
                than guessing Moderate every day and the best on the site. Two different approaches tuned
                separately and both stopping at the same number pretty much means that is all the weather can
                tell. The more useful result for health is the version told to care about
                the rare bad days as much as the common ones. It caught about seven out of every ten Unhealthy
                days using only the weather, the season and where the city is. But it also raised about three
                false alarms for every real one, so it works as a heads up and not as a replacement for real
                pollution readings. And every approach on the site basically agreed on what a bad day looks
                like, hot and calm and dry in a city that already runs dirty, with where the city sits counting
                for about a third of the whole picture.
            </p>
          </div>

          <figure className="mt-12">
            <img
              src={asset("images/eda/03_pm25_timeseries.png")}
              alt="Daily average fine particle pollution across all fifty cities over a full year"
              className="w-full rounded-2xl shadow-lg border border-gray-200 bg-white"
            />
            <figcaption className="text-sm text-gray-500 mt-3">
              Fine particle pollution averaged across all fifty cities, day by day for a year. The
              slow rise and fall is the seasons at work, while the sharp spikes are the episodes,
              the wildfire smoke and stagnant cold that push whole regions over the line at
              once.
            </figcaption>
          </figure>
        </div>
      </section>

      {/* Research questions */}
      <section className="bg-[#111111] text-white px-6 py-24">
        <div className="max-w-7xl mx-auto">
          <div className="mb-12 border-b border-gray-800 pb-6">
            <h2 className="text-4xl md:text-6xl font-medium tracking-tight">Research Questions</h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-12 gap-y-6">
            {QUESTIONS.map((q, i) => (
              <div key={i} className="flex items-start gap-4">
                <span className="shrink-0 w-9 h-9 rounded-full bg-blue-600 flex items-center justify-center font-bold text-sm">
                  {i + 1}
                </span>
                <p className="text-gray-300 text-lg leading-relaxed pt-1">{q}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Q&A answers to the research questions*/}
      <section id="qa" className="bg-white px-6 py-24">
        <div className="max-w-5xl mx-auto">
          <div className="mb-12 border-b border-gray-300 pb-6">
            <h2 className="text-4xl md:text-6xl font-medium tracking-tight">Q&amp;A</h2>
          </div>
          <p className="text-gray-600 text-lg leading-relaxed mb-12 text-justify hyphens-auto">
            Each of the ten questions above answered using the full year of readings for all fifty
            cities. A day counts as a bad air day here when its AQI went above 100, which is the point where people
            with asthma or other breathing problems are told to start taking care.
          </p>
          <div className="space-y-10">
            {QUESTIONS.map((q, i) => (
              <div key={i} className="flex items-start gap-5">
                <span className="shrink-0 w-9 h-9 rounded-full bg-blue-600 text-white flex items-center justify-center font-bold text-sm">
                  {i + 1}
                </span>
                <div>
                  <h3 className="text-xl font-bold text-gray-900 mb-2">{q}</h3>
                  <p className="text-gray-600 text-lg leading-relaxed text-justify hyphens-auto">{ANSWERS[i]}</p>
                </div>
              </div>
            ))}
          </div>
          <div className="bg-amber-50 border border-amber-200 rounded-2xl p-7 mt-14">
            <h3 className="font-bold text-gray-900 mb-3">The questions that could not be fully answered</h3>
            <p className="text-gray-800 leading-relaxed text-justify hyphens-auto">
              Question 6 and question 8 are only partly answered. For question 6 the health numbers are one rate per
              county, so there is no way to separate the air from everything else about the people who live there.
              For question 8 nothing in the data says where smoke came from and one year only holds one fire season,
              so a big spike can look like smoke without it being possible to prove it. Every other question has a
              clear answer from the data.
            </p>
          </div>
        </div>
      </section>

      {/* Data sources */}
      <section className="bg-[#EBEBEB] px-6 py-24">
        <div className="max-w-7xl mx-auto">
          <div className="mb-12 border-b border-gray-300 pb-6">
            <h2 className="text-4xl md:text-6xl font-medium tracking-tight">Data Sources</h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {SOURCES.map((s) => (
              <a
                key={s.name}
                href={s.href}
                target="_blank"
                rel="noopener noreferrer"
                className="bg-white p-8 rounded-2xl border border-gray-200 shadow-sm hover:shadow-md transition-shadow"
              >
                <h3 className="text-xl font-bold mb-3">{s.name}</h3>
                <p className="text-gray-600 leading-relaxed">{s.detail}</p>
              </a>
            ))}
          </div>
          <p className="text-sm text-gray-500 mt-6">
            Air-quality categories follow the U.S. EPA Air Quality Index standard. Coordinates and
            counties for each city were resolved via the Open-Meteo Geocoding and U.S. Census
            Geographies APIs.
          </p>
        </div>
      </section>
    </div>
  );
};

export default Introduction;
