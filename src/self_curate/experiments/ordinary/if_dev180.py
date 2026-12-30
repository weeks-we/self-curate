"""Opt-in lab-only format proxies for the frozen 180-task split. No semantic grading."""
import hashlib
import json
import re
from collections import Counter

# SHA256(id + NUL + stripped instruction). Never keyed by input order.
RULES = {
    "44b258f9a0e4f1acb8c4438faa958833aafbf9d9364ae9da85bff24d39968d91": "en|inspection:2|reinforcement:2|caps<=5",
    "53ba66aeab9c741e6948778c0aee1ca9d0e2c666780712b7c6550a6d10be688b": "en|upper|ps|nc",
    "4eb1be3f36d0889fd71f5379f26315b3576d6fe541b780cebfe2aa01e4a7b509": "p=2|slots>=3|each:caps>=3",
    "b42c290588f2df14c8e73e2151aff792eb251bd6c5af5a22fc917d5580ebc9eb": "w=200|p=3|p2:JOIN|ps",
    "8ea1a916ad7a49dc3dce60b3d26a57a587a4fa6206709bb7ba474ad4091ba42b": "!profit|!competition",
    "73b37a9961d3e156d77997adb230b28443079d61597134e09ae34721bb9c28e8": "en|upper",
    "dc9aa413681c70c81dfbf08e404a59e4781cd7cb8d4ea2872b9b0c33ac7e5c73": "json|price",
    "9fe206e35f7718711df616ee00496a0476f2605d9c0430311970108e472b833c": "p=2|each:diverse array of organisms:2|en",
    "d2b5af0e45c116afd4e97f0c6eb31abd3d04c5ecf2685394f4072bbd2e0a700e": "en|lower",
    "829ef01c645b665f5ea299ed5f0a39a5a1be688c781a55f2a28d375891fd52e7": "en|lower",
    "1a15581c3eeaf77f98a0ef63c1536d87bba8e75f30491b59e08db8a79656949e": "en|upper",
    "d8e85e66bab40f713edb56082c2d7885e35c5ef27e931e00eaf093e9dc502805": "p=3|each:{{|each:}}|nc",
    "fe9eafd3fc13300a883c036bfda2b6cd9658f0eacfab5814daa849ecf7b19aee": "upper|en|quote|lines=3",
    "4c4c31a4aa145b1f6adb30599214035f40c288bdbb055fc43957404f9a913a75": "json|list2",
    "e774088728c5cc8668d2620d7fb097017eeb97d1cff8c50cc83f6c430b9e5fa6": "json|sentence_1|sentence_2",
    "dd298e8f72777ee933b013c97356b3c1d99891e69362d32485150ca52a3885fc": "en|lower",
    "eade5b2fdb52d1ee6dd8667b5ca8e86c6f58e2d937e6536f0379f7cc333c3adb": "en|lower|nc",
    "b5edb58cf0005da9726edcc5069e02ab7307a303a0713df7fec1593d8f8f0a2e": "pair",
    "be9426be3803cfa48883c334b9ed3b4863b46c37a43bcb5bf68f5ad98aa6ce43": "magnetic field strength|noise reduction technology|!expensive|!outdated",
    "5528847e2955f6cb2c69100f1e750b9bba077dd88bb61b30c6efe3b8dad73ba7": "customer:4|innovation:2|$Our customers are our greatest asset.",
    "92b00b91ec3b9031a864122db33e89f75fc1f355a6dfdc5ada888b0ede9e9f09": "first:w=120|p3:Moreover|Together, we are stronger as a united Europe.|quoted_prompt",
    "90e1801093dddd4eca784eba3fa2ab687e700b4117fcd0b5f966b8b123b63d74": "dash|each:caps>=3",
    "7f73614dce1db626ffc2724727474e5e82213d10dc852b42a8ba8d89b9012a6f": "bold>=3|ps",
    "64f9009d23dbf39df0a7faecd9bbdcbd8f7b1556f0816441672683eb9bcb9c90": "phase 6|fr",
    "b93433ef2649e29523a65b163efe4cf22a0b36c8953c67fda0ebf85738678a99": "upper|en",
    "7d2ac88af2d39d8584ad0bb43b8e8667f87a79fb322169158487cbf2cf0ebe47": "p=1|es|bebé:3",
    "18088e967b185c9fe50c018d579439352cd69557dae792d8ea011bc5f4f32302": "ps|upper|en|w<=150",
    "52662a47391ee6db443b5bf38736cec35f9379b120f41a565945eb78fd665c26": "close:End of report.|s=12|sent:policy:2",
    "1a3f722e8aa189dffd2193c76c2bad7e122c9896273566d397097234d5d3827e": "empathy:4|resilience:3|Understanding|a journey worth taking",
    "45e857c28cf6daa3b2c91821fc73ce5a9fea3423025536667ec0370f35038c5c": "blueprint|garden|lantern|stars|nc",
    "01e35deabc67ad38a8d43db7b32323f66067f0c6fd09d34521092feb7f776ddd": "!foreach|!var|!select|// LINQ method syntax example:2",
    "62c988111c06187a5fea0eb8ec9075cf11868d3cc5e2637bc3964f439d4630cf": "p=3|slots>=4|quote",
    "319fe586d349ac504125749e85796456a15437fc6707d08d6339cc4ca006036f": "items=5|short",
    "bd3dcf9ffbc708cde9d9707916ba095a52f60b16cee5798236f1d8d2d8020af7": "slots>=3|documentation|p=2",
    "0959bf2c19b6545489cc053f485e835febe1362c75f87ed2498ebc34b47f4bac": "slots>=3",
    "0560612a45979886fe1c0d1188e535cfc9be5784cee789bd28c4a6b6758ab6c0": "p2:Despite|transition|community support|employment opportunities|mental health resources",
    "a72501d6dbe5e8d4c1aea7468bb265eac0aa5cc01ab1c2d79e9b1d3473167c22": "p=4|first:w=75|^Recently|p3:Additionally",
    "1325e311458bf45e079e08b2770e6233049b1e1f5760b2fccc7c6585dbb6694b": "Almelo's economy continues to evolve, reflecting its resilient spirit.:2",
    "b7be0ce2a0e843c6e615f19b9d6374eb948212b80597c9d07f6bf79daa46639b": "$Despite everything, his love for Kapaz only grew stronger.",
    "2a0f06932498d22d556c64b22776fe304b061562ec169406260e964a68e7088f": "letter frequency:2|s>=6|sent:basketball|en",
    "b1957894723858619da9f470b4e3840957dc3172843cb3340bd6a84407f08646": "slots>=3|items>=1",
    "951b3a209ba924f1d092ed203f51bcb4f8f13a9d0d8c00260511d6a0529ebb78": "p=1|ru|история:2",
    "9a253621982af7771ea7d323d35fc6ef97590b8ef4dbd354c8c18d3d18b66dc5": "pair|both:s=3",
    "9011a3b037516ac5603a58ae916d9c95d1f7d514bcceb9c7ac56c5d46f6c1943": "w<=150|mindfulness",
    "e1f0d520f7b43dddb5ca59baf98f714bed5806667abb866b2b27ebcd8bb3998c": "$As the buzzer sounded, victory was ours, and the city of Boston roared with pride.",
    "9193e05e42545e9cf6658f1d0ff3f0cb98195c9a75ba31db10586c46426a019e": "quoted_prompt",
    "6603ff5452aca0e9c4015e606cd1cc6b94c08da38146def4e12e25d6ef1aecf0": "s>=5|sent:a_count>=4|[Career Demands]|[Family Commitments]|[Personal Reflections]",
    "28771faed01bfb7ab68487c334061284d256647b9e53f223296e3686e41b257e": "en|ps|nc",
    "3d8b3e35f57052ac07f57fe005cd79d9fc48e3b251f2405b695f319c04c4fc34": "part 5|fr|nc",
    "c81dcb70535911dc182f4181588728cf6602c725a68fc79f5ba7e93bd655e44f": "Introduction|Claim 1|Claim 2|repeat",
    "8d3a7549a7adc39fb676dfb9e6f00cb0d09bf51ccfea73dea68183e379bdeb34": "pair|both:slots>=3",
    "61d89ab810e029730688edcded3685c29da682d378fdb101cbc5de62a7031119": "numbers>=1|w<=150",
    "3cac52cbc9cba4463d3d59c487481efd303f662b7df50931c9f30918c14c5d8f": "p=4|^Traditionally|$confirm",
    "8bb5b1bc07522994c65740ba022c78b382fd6e5f4b93711458d1b4a2ca5a94e3": "Smart Home Setup|Note:|ps",
    "ea14738b5a1303f2ec71062c7c21411473993a87e732c60edd335c233370213d": "repeat|And that is how precision medicine works.",
    "42518c11e5122febf9674515beea53ef98ff0430381501e09f323404232bfdf2": "en|lower",
    "b5f3ddaac32cb3ceda7e010006e4ec7e0f62645fe2c641da607b6285ec440084": "sections=3|sectioneach:texture5|nc",
    "5ba4606bae66a2d69f79676e6ff0ca8a240e25f6431a5ddeffb8867f8daa4056": "nc|ewords>=3",
    "73ae24945aa335e64b06994783e270a032d6856508dcb5100effeebac88ed2be": "brew-tiful experience|ps",
    "1968c326a45cf00a8b77ff77e3d15292b383ed9fb93ed98b9f2ee675641ef5db": "items=5|en",
    "09f65c6a669108f412401ce49381906e910138528ea38eb4d47f8e1b3315ccf5": "^Recently|p3end:technique",
    "9ab6e83c8e366fa00eb6bace0acb2e077b9310ad4647ce9dca0ee1701c893f40": "json|methodology:3|description:3",
    "348da010f728946b2a76263390102b021c25a347a6c943baf97690102b188c79": "upper|slots>=3",
    "5360a641602471f765d4d20448e6ea8f58c591df252d06aa989e39c5c52cdb41": "resilience|fear|adventure|ps",
    "004e84047026699b3d4b6dbc2e7920e8751519adf5aeb6e65c2ffd5ad85e02da": "and|nc|quotes>=2",
    "a2adee319c2dad134723936c0b91d457702e031c6cbb1db414d010229a2eceb5": "section 6|es",
    "5cd83d4bebed6b87d84fa138131bde54846ccb18ef6665371c43de24288ecbf2": "CLIMATE CHANGE:=2|ps",
    "720b5de600ab04b30fbd88c3ba62d9b097238a3ddbfce2f4ad19a1ad8dda2277": "quote|caps=4",
    "b7af5c52353459d91fd9abe9481acfacc52f6e77b00f2820b74d4d13fc60937d": "en|p=3|bold>=3",
    "f2679e638ed98ae12963d2f674f7dfddee94c4155478958fb11629323a37ddca": "p=3|^as part of|$in english and lowercase",
    "fbac114e2baca575bfdf48b158ed5cf3ac8bce887b27f0b08b9292cc7206a7a9": "dash|^Understanding|second:probability:2|p3:Conclusion",
    "3e0abebb95a36b7b3a967655f6d0634b54f1944974f0b27a6855d365357dfd49": "pair|both:$Perfect for a Chihuahua!",
    "fdbcd8c3de5dbbe2aaebce5ca80e4040463d3a6df2cbb50168b356bc872e8191": "json|lower|nc",
    "64cd399e56ca4563aaa7feae76aa76415991df1787b213e71b30ac72a9c770c6": "en|upper|slots>=2",
    "98b340310f9508abea570aa13537a366b522af05e95526914af02b7ed1d4b3ad": "bold>=4",
    "41b7563529e4940998e5d9fc7255824e97c42b2cefb45a3275b47ad24edb1ea3": "p=5|each:fusion:=3|each:spices:=3|each:flavors:=3|each:journey:=3|each:e_count>=20",
    "d71d4410b506be73989d4d27f53e61a070501af41e3d39a60a56a9e1809dd26f": "items>=4",
    "8c4eecb16dd25cbe96c369480365ad40589436c01fcec2882dbcabadf644e60f": "$As the final bell tolled, he knew he had found his true home in the chaos of the ring.",
    "e4b72d95c6824103b0b800eee7178a047660d862b93ad171cb47dc9cd0031b75": "pair|!magic|ps",
    "0fffa9c5c3b3ad4f6af726232511f513bd6c39ba8681c17445fe97075a36121d": "lower",
    "ef896bcda87e9e05a61483415b60654441c028d470b2333b6e6369de6d01df6d": "focus:4|target:3|$With determination, I will hit the mark.",
    "30658024a656321903744c8299d08bebf45bb0b960c62c9d07022df45fa410fd": "p=3|butterfly|symphony|puzzle",
    "127156e54e4ad608ea2a430df5a2d0e33366b999bca9c13bff759996d923d078": "caret|homeowners association|restructuring|equity",
    "0c6a8bcb561c5194b62d0a2b485d5b78679cd5731b9dcccaea7da7744f038355": "thirdsent:type safety ensures reliability|ps|en",
    "25215a66235441307c7e57af74a6a135008581fe107686cf9a24692bdf127d69": "s=8|sent:o_count>=5|nc|ps",
    "f317166364c3e5b440f3bab9dbc28baf59023226871c6d5fe718fe25eff65ea4": "p=1|quote|en|upper",
    "d30350e32f937f54ce5b53f2bb756bc3b12ffbeace0cdf875da1fa5e06bf4114": "building bridges, not walls|quote|innovation|resilience|global vision",
    "39393f2fcb02e2ae01d403a7b64b0f19e9e3a3b9bb7439c269d7574f7051443a": "pair|en",
    "bd67ec6f5c6ee18d033194bf707e32c91f24eeec76759e69f4da9cd537c55ccc": "$This film reflects ongoing conversations about race and representation in media.",
    "86094a415cc7a6f7f2091c4fc1538cdd78cd76568840627de2ebe50b60100d9c": "ps|upper|quote",
    "41aa139c466e8136aa449292cc27cac5017b062526624eb7478f377914ae2b08": "And as the fog rolled in, he felt at home.|$But the sea always called her back.",
    "b1649b4d8fbeb5886e9e948b9f1a853efaeb196f50cf1a9e586d97438d9b8a38": "Their journey had just begun.:2|nc",
    "bc75ed1e3887188939d051b8e222342a39c94d4acf19dff6e81681005bd0cc8b": "angles>=1|sections=3",
    "cfdedcf1373901ae56e58491279baa77146521542218df8ee97d387d616988ee": "bold>=3|ps|upper",
    "fb60649ef88e778d33a06a7547cdfba6150664a06e8dc3a2a56aeec0e087030d": "ru|p=3|each:angles>=1",
    "47349caa9c17dab93e42281ceb8216dd9c9ffe1fbbc8aa0e969ec8dff367f380": "$THOSE WERE THE DAYS|!boring|!ordinary",
    "9bcc4d17a7faa2c77dc830e8f2fbb140f736a045e3fc496e7a5805260fa29dda": "sections=5|nc",
    "785450b897eb582c5123b78ce61ce34dfc2e4afba9553c5b81a1fa2a69c6d0ad": "HR Challenges|quoted_prompt",
    "e18a61e67f990f2dffcb950a693e6a87d8f18c3d182e7f8ddf822a571c22e903": "emerging artists:3|w=150",
    "59df247aeb1b04b7aee810f34110c16bde6702482b19b951324be25c9f220010": "pair|Engage|Promote",
    "10c03615cd65664dd99127b3ca86412a5be52ae7f3b28b799ccdbe19dd8f53ac": "!World War II|bold>=3",
    "00d265ce54152c414fd357b78584fc9866422630d7aab91f7451580ec6aaf1b8": "choice",
    "0cc4da6f576ca1e9fe0e911fd15750095e477b4e442f5bbe354df561281ecf08": "json|ps|caps=2",
    "84cb875e79ab5c8c8a6c1dd95a1c84ae5255769f05bffa074b45ae26ee180256": "numbers=2",
    "73e252aa15570f9e618290ef1e36feb0c56011d3ba187280a47726e446ada7a0": "items=5|upper",
    "46449cfe1658515cfec7a0d0963173abcf93c851997470688101fa35158a99a2": "nc",
    "f04b3f7f374f6c344e8e4edfaf7ad6053ab529650d2c4b20b3033183dc479836": "lower|w<=50|$functions",
    "22f2257f308806e27bbd6ce48d3d254b30959edd126be15ebef3c3a936a9933c": "slots>=3|participate:=5",
    "56f82c8c0a3511f53443b859dd83c5d8921606216cd7242d8c187417d2672bd0": "lower|aristocracy:2|influence:2|politics:2|european:2|british:2",
    "a1cc2f56dcf2d617b55a9f901a4246df134d35a220aa5324d468717b2c6ab961": "$Standing beneath the soaring green skyscrapers, he felt a deep connection to the city's evolving heartbeat.",
    "5532a2baa0389fbf6f20d65b5ff6463630898e4595465de03bd8ecc95e26bc61": "diversity|museum|representation|$These articles will enhance your understanding of diversity in museums.",
    "5d613a042e3fc5656bd6dd545aa8f750c756bd0dc157dc2f98746c73dade73ff": "$THE FUTURE DEPENDS ON OUR UNDERSTANDING OF THE PAST.",
    "1424703ef9db0ef770f83baf63b9eeb71f7ded8c3e257e0f3b0a2d8d3b85cea4": "capslots>=3",
    "0ab03517c78ec820dfe799f16da513ab5a1b07b98362f060875a7cd6c3de845a": "repeat|s=4|legislation|democracy|oversight|representation",
    "59ef101d56866b4822272b673fab6fc05554c364e27e643d6d0a1bd31d08a8e4": "json|quotes>=2|en",
    "b139a40b8d911c6c562ea3e6021b802ddd22177430e3e1626f0377fbd90811eb": "ar|third:التنوع|items=6",
    "2e8d1aba37a086fe4f6b0609a71cbb43ea0d91bef351d28e422e60fe53b27383": "Xu Huan:2|goal:2|assist:2|match analysis:2|w>=150|w<=180",
    "b44984bd576dd40e68ddd8bbd697c03d3626e20537757b5351fdbd2efd4041a1": "w=50",
    "c712d273478049b3a607eee29e196f830dc0900b9667f2a68ac3672cdb5622e0": "pair|lower",
    "91e0ffafb5ad35c9599d7cf64c45b11e038cef13353cf8757d4939749f877cbc": "es|!solar|!compact",
    "8e99e882dd63c2b762d1ec2608acc673cabdbdc2af79e501a24be1591fc7c7c8": "p=2|each:insightful:2|contribution:3|FREQUENTLY:=1",
    "669b4b2e241f2958edb92a1b2915fe028c2f7cd99d7a8f89e5f78495c9134d6c": "p=3|each:^Gardening|each:nutrients:2",
    "a3c7d16afb1dde262f7517b8f47b03b68794ea4130627ddf407d1ee4c65954e8": "p>=2|lower",
    "22149b4a2c41d984212cd8034abce82f6b0ed463450d327ef339ca8e92a1c334": "p=5|each:angles>=1",
    "7606463e296b1ce94ffb731c556b3c16e137cdfd53babe29d396ded6a7861e6f": "pair",
    "d8bdfc3b5185e0fad6ba4eba8ef2b748a04db41f48ec842571ef6c8d9a3b3a84": "close:Dance on, dream big!|s=12|sent:energy:2",
    "5403f74b32c4179c98c88a339ba9fc79d28feffa4925655a30f17c85d4a1c700": "question",
    "78391a0b9e9c3dd4f1591565e5c471457d9327ab6e41f56c63c971469b94bc78": "p=3|each:[[|each:]]|each:slots>=2|items=4",
    "6e9f7b0a4952dcc30a4a1986643d54230fbed9789645ceeac71cfb3f15392386": "stars|each:$inspired countless artworks.",
    "26af9d4a5d76904909f3c7a9b23dd4f6e1d93d1e942ee6d47fb1869964fc4af4": "nc",
    "7703e5102d242595a964df4cebf32bf7717aebec02920084c14e9e0485280664": "items>=1|w<=80",
    "44357504e60996b5eaf58e7abb9fb26c8b434fc197236bbfd17eafea7fd67bd2": "json|en|upper",
    "e815dacf0a95e0365603d7cb7fc11d7710ec667399e934674929a7c79baa468a": "w>=150|w<=200|harvest:4|soil:3",
    "ad4574573d31a4acd677f211959cba7c82c07cc13e01e3ae80635a67e89816c8": "quote|comic opera|Viennese influence|musical innovation",
    "777ca4ff2e4e9e4ade817a370c001315556cba02abbfaaf6973514c472f1c3dc": "ps",
    "f903b0ad1d26018cc0ec7b2a4c4e6c0c9f67f0fd626e53efacec4ba0042c5a8f": "p=5|p3:However|$The roar of victory echoed in the night.",
    "a91e48b8e0a5307a93fe43bfeb1f7a799bf73b943d56352c1bf0119df0264056": "repeat|s=4|ps",
    "c22886e302d727b8f317cafe1b774187e35c70b8b58eb66d7ee59fba26f2bc07": "sections=5|sectioneach:p>=4",
    "e48dd82d8d75deb5061539eb033eaa9963ece54fb012a24ea5a9aaf80510f660": "lower|emotional well-being:2",
    "468a72ff9789959628dec6a89158950c2ae41ef62bf8bba7966b08c490c5872e": "lower|sections=4|sectioneach:w>=150",
    "70d768ce6372a003eaebf18118c489174c4295809a045b70fb30e32e6d3ce4a1": "question|CLIMATE CHANGE:=2",
    "5aaf82a81f8d04bbef366b9aa0a664b70b9e5b7ceb7f116f445a989d68708075": "json|jsonparas",
    "8f6290fab06d6cd8b18a812363d6eda412196fa141eec57e1bd8e08c8561d89e": "items=2|s=2",
    "6986b30c21ef07a4f3680915bda9401468c75f1bea2fd6f04cacf93f4b62f5df": "close:With gratitude from a grateful alumna.|s=12|sent:entrepreneur:2|nc",
    "3194fdbc28678c7d42fd36955f35d0acc3c3295a5ccb1bbc4d0df73dab32dade": "p=2|es|impacto ambiental:2",
    "b004c585c2ca2d2ea6ef2b734a7330f73b28d201b7cd5d8dba2431d8c2bae892": "!innovation|!collaboration|tradition:3|ps",
    "cad9fb5b5332bd7567cc99ff19166d6544bc1d3850abccd0dca02018362ec1d5": "pair|Draft 1|Draft 2",
    "53ca0fc9451767845e59b6f3d338da2c8feabf7362e9a7fe698b485b8f7aadbb": "bold>=2|nc",
    "766a582778818c7ed4dc99c023ce88965afe6d502d50637c8b519b8d4796db4a": "s=6|sent:peanut|sent:AND|nc",
    "19fbf4bb604d7bd11451fea9e047fdd6503588b29c22c5bb3e890c659bb12ab4": "nc|sections=3|sectioneach:p=2",
    "ce03e04d6a736b6b0e95456409c520f9f9e0c8275f94b3d1adf7070c69040da2": "slots>=3|repeat",
    "ec7604859350201342fa4c63b2d6f5cefc1aa58017a8f295c9bd1d88cde9a3ce": "$And that's when I realized I had been talking to the wrong person the whole time!",
    "cb238295aa94c88b7996ab4ce36d6dbeb0c9458d2e83e3aafd29277498dece5c": "p2:Materials|quote",
    "03cff585814714d7ab5bea0c0c4d43ecf18710cd895c1c1f1bc246ca3a331879": "adventure|mishap|repair|$With a sigh of relief, they promised to be more careful next time.",
    "e9610fa63c2819ecc473f06ee2d9f7d58dcd31576d98fa7687434cdbb642b6c7": "en|lower",
    "572215bba83ef675e18ed7a6858fa2d207bde6c59e828aa69a4ad596c68d60be": "s<=4|In conclusion,",
    "ecb0094a294ce09908a81ef5a88d9ef65ffba363f1f7d79cd45b1fd8f11ecd09": "s=1|nc",
    "a321557876e938927a8f11d06c4a859e89ba11b73ab22ff08175d52628b7d8af": "w=250|$and the spirit of a nation reborn.",
    "786188657026566d9eb25877aef2b7c591aeb8d823a77a9a37cbe33e330fb1c5": "resilience:4|calm:3|$Together, we will find your path to peace.",
    "5c19c06c96d58ba3eef69768cbbec33da35b7a4b9de4ed24747d0f7872a62d37": "lower",
    "46cf60dcf076e6ce38ee1e509aa0786226b54d1b8d3a77802a288be9707a0bc8": "p=4|^Captivated|items=3",
    "06af7e3033e413ce26570bbde37fa405c112d5e18c53855d65d44cc1f94a77c2": "dash4|each:angles>=1|nc|p2:Historically",
    "8bed4aa085086f4fd60b8e6077bd29728397da3de5f593f209b8ace1ef04f83c": "items=3|bold>=1|repeated",
    "9499c64dc857d1a12b1a34db97bbedb4f5e0d6d99a5a0b43c7068bac4fb36e14": "cy|cymuned:2",
    "4912a10b4e1a0dc02c19eb2342b1fbe6e5494ae3aa4a9572422871e768204026": "p=3|each:bold>=1|$THIS IS THE BEST CHOICE FOR YOU.",
    "35cb19babf6a19099677bf3a7b028d1195cccae033a0de8e7a88190b72b4931b": "sections=5|sectioneach:s>=10",
    "b71bc0e0bc78d08b4d55411c8a8e44e3e8598d6a83e2a83f78aac30e27e1bdd0": "pair|left:en|right:es|both:caps=3",
    "3c916ba96ad5d1bce42bd548138183c403155396da19fd90591b955c98cfa291": "!pest|!yield|upper|longsecond",
    "c08e2027bc8cebf4d282a6d481460d6774d6b9aade5332621673867dfba99b09": "s=8|sent:Methodist:3|repeat",
    "2aa0c31852c66dcefde474e7de56a425934c936e2da47183b369966ea6d7b346": "json|End of tournament list.",
    "23a0e312d9a9f206a756ae539e60d3369867ce3dc2f8a5006a595c4e0ec425d3": "w>=60|w<=80|authenticity|vlog|community",
    "4386ab846266368a8d6c2c84769eecff012fd6f42ed3aa36bd80a510bed2cf32": "caret|blockchain|regulation|data privacy",
    "388b5042266e8e681014ed3ac3825c16367ae0071f1d3896d8a0c0b818cd85df": "!modern|!pharmaceutical|!chemical|bold>=3",
    "df2091147dc3ca1de484bc061a2373646411279e92a12aaa05b5a006eac928a0": "pair|lower|both:frequency|en",
    "8a6e2950bd83009ec28b84fc1399d84605d1d839ef731f454a3805e03dfadfe2": "nc",
    "9c682578a5a284129a38ad09802cb4ed5d49046dbefad1476f2767e009b45624": "bold>=3|nc",
    "d04f96cb5fb938b2b1b749fbe318ede6d390d7f6dc9355c9d67bbe57c2e11670": "bold>=8",
    "b1021bcb6df4fc249d767b6cae53a48a54b21e7333c3080b40d6d76a4c02cff6": "ps|nc",
    "94433bcc519e2ee62602d701b72c11d2d09a3843a40de4cf7b649990f63ec0a6": "two_stories",
    "771924e075a43e234b5fb5b1997cc2439e91c472039bf9e1f6fed5d19c0cf36e": "!monotonous|!predictable|bold>=2",
}

LANG = {
    "en": "the and to a of is in for with your you this are it that on as be an i can we my from by or at",
    "es": "el la una en de para los las que del con por es y un se",
    "fr": "le la les de des dans et est pour une un du avec sur",
    "cy": "yn y yr mae ac i a o cymuned",
}
SEPARATORS = {"dash": ("---", 3), "dash4": ("---", 4), "stars": ("***", 3),
              "caret": ("^^^^", 2), "pair": ("******", 2)}
PATTERNS = {
    "w": r"\b\w+(?:[-’']\w+)*\b", "caps": r"\b[A-Z]{2,}\b",
    "slots": r"(?<!\[)\[[^\[\]\n]+\](?!\])", "capslots": r"\[[A-Z0-9 _-]+\]",
    "bold": r"\*\*[^*\n]+\*\*|(?<!\*)\*[^*\n]+\*(?!\*)",
    "angles": r"<<[^<>\n]+>>", "quotes": r'["“][^"”\n]+["”]',
    "items": r"(?m)^[ \t]*(?:[-*•]|\d+[.)])\s+", "numbers": r"(?m)^[ \t]*\d+[.)]\s+",
    "ewords": r"\b[Ee][a-zA-Z]{3}\b",
}


def parts(text, sep=None):
    return [x.strip() for x in re.split(re.escape(sep) if sep else r"\n\s*\n", text) if x.strip()]


def sentences(text):
    return [x for x in re.split(r"(?<=[.!?])\s+", re.sub(r"(?i)\bp\.\s*s\.", "PS", text)) if x]


def test(rule, t, prompt, sep=None):
    if not t:
        return False
    p = parts(t, sep)
    s = sentences(t)
    sections = [x.strip() for x in re.split(r"(?im)^[ #*]*(?:section\s+\d+|\d+[.)])[:.* ]*", t)[1:] if x.strip()]
    if rule in SEPARATORS:
        char, n = SEPARATORS[rule]
        return len(parts(t, char)) == n and t.count(char) == n-1
    if rule in LANG:
        return bool(set(re.findall(r"\w+", t.lower())).intersection(LANG[rule].split()))
    if rule in ("ar", "ru"):
        return bool(re.search("[ا-ي]" if rule == "ar" else "[а-яА-Я]", t))
    if rule == "nc":
        return "," not in t
    if rule in ("lower", "upper"):
        return t.islower() if rule == "lower" else t.isupper()
    if rule == "ps":
        return bool(re.search(r"(?i)\bp\.?\s*s\b|postscript", t))
    if rule == "quote":
        return t.startswith(('"', '“')) and t.endswith(('"', '”'))
    if rule == "choice":
        return any(x in t for x in ("yes, 100%", "No, no way", "not sure"))
    if rule in ("json", "list2", "jsonparas"):
        try:
            obj = json.loads(t)
        except (ValueError, RecursionError):
            return False
        values = list(obj.values()) if isinstance(obj, dict) else obj
        if not isinstance(values, list) or not values:
            return False
        if rule == "list2":
            return len(values) == 2 or any(isinstance(v, list) and len(v) == 2 for v in values)
        if rule == "jsonparas":
            if len(values) == 1 and isinstance(values[0], list):
                values = values[0]
            return len(values) == 3 and all(isinstance(x, str) and len(sentences(x)) == 5 for x in values)
        return True
    if rule == "short":
        return all(len(line.split()) <= 15 for line in t.splitlines())
    if rule == "longsecond":
        return len(p) >= 2 and len(p[1].split()[0]) >= 8
    if rule == "two_stories":
        return len(parts(t, "***")) == 6 and all(len(sentences(x)) == 3 for x in parts(t, "***"))
    if rule in ("texture5", "repeated"):
        counts = Counter(re.findall(r"\w+", t.lower()))
        if rule == "texture5":
            return any(counts[k] == 5 for k in "texture textures encoding compression mapping pixels blocks".split())
        return max(counts.values(), default=0) >= 3
    if rule == "question":
        return prompt.split("?")[0].split(". ")[-1] + "?" in t
    if rule == "quoted_prompt":
        return prompt.split('"')[-2] in t
    if rule == "repeat":
        return prompt in t
    if rule.startswith("close:"):
        return t.endswith(rule[6:])
    if rule[0] in "^$!":
        if rule[0] == "!":
            return not test(rule[1:], t, prompt)
        if rule[0] == "^":
            return t.startswith(rule[1:])
        return t.endswith(rule[1:]) if rule[-1] in ".!?" else t.rstrip(".!?").endswith(rule[1:])
    key, _, rest = rule.partition(":")
    groups = {"each": p, "sent": s, "sectioneach": sections, "first": p[:1],
              "second": p[1:2], "third": p[2:3], "thirdsent": s[2:3],
              "both": parts(t, "******"), "left": parts(t, "******")[:1],
              "right": parts(t, "******")[1:2]}
    if key in groups:
        return bool(groups[key]) and all(test(rest, x, prompt) for x in groups[key])
    if key in ("p2", "p3", "p3end"):
        i = int(key[1])-1
        return len(p) > i and test(("$" if key.endswith("end") else "^")+rest, p[i], prompt)
    match = re.fullmatch(r"(\w+)(>=|<=|=)(\d+)", rule)
    if match:
        name, op, n = match.groups()
        sizes = {"p": len(p), "s": len(s), "lines": len(t.splitlines()), "sections": len(sections)}
        if name.endswith("_count"):
            value = t.lower().count(name[0])
        elif name in sizes:
            value = sizes[name]
        else:
            value = len(re.findall(PATTERNS[name], t))
        return {"=": value == int(n), ">=": value >= int(n), "<=": value <= int(n)}[op]
    freq = re.fullmatch(r"(.+):(=?)(\d+)", rule)
    word, exact, n = freq.groups() if freq else (rule, "", "1")
    count = len(re.findall(r"(?<!\w)" + re.escape(word) + r"(?!\w)", t, 0 if word.isupper() else re.I)) if word[0].isalnum() and word[-1].isalnum() else t.count(word)
    return count == int(n) if exact else count >= int(n)


def check(task, answer):
    users = [m["content"] for m in task["messages"] if m["role"] == "user"]
    if len(users) != 1 or not isinstance(answer, str):
        raise ValueError("Expected a single-turn dev180 task and text answer")
    prompt = users[0].strip()
    key = hashlib.sha256((task["id"] + "\0" + prompt).encode()).hexdigest()
    if key not in RULES:
        raise ValueError("Unrecognized dev180 ID or prompt " + task["id"])
    rules = RULES[key].split("|")
    sep = next((SEPARATORS[r][0] for r in rules if r in SEPARATORS and r != "pair"), None)
    t = answer.strip()
    body = t
    if "repeat" in rules:
        body = body.replace(prompt, "", 1).strip()
    if rules[0].startswith("close:"):
        body = body.removesuffix(rules[0][6:]).strip()
    failed = [r for r in rules if not test(r, t if r == "repeat" or r.startswith("close:") else body, prompt, sep)]
    if not any(c.isalnum() for c in body):
        failed.append("empty_payload")
    return {"passed": not failed, "failed_rules": failed, "checker": "lab_dev180_format_proxy_v1",
            "official": False, "rule_key": key}


if __name__ == "__main__":
    import sys
    from pathlib import Path
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lab24")
    ids = json.loads((root / "dual4090/if-split-preview.json").read_text(encoding="utf8"))["dev"]["unique_ids"]
    found = set()
    with (root / "if-pool.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in ids:
                result = check(row, "")
                if result["passed"] or row["id"] in found:
                    raise ValueError("Invalid or duplicate dev task")
                found.add(row["id"])
    if len(ids) != len(found) or len(found) != len(RULES) or len(found) != 180:
        raise ValueError("Incomplete dev180 coverage")
    print("Matched 180 IDs and prompts; lab format proxy only")
